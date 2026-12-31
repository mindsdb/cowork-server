"""Cowork's own skills come from this server on desktop, in cloud turns and in direct answers."""

import re
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from anton.cloud_turn.session import _stage_skills
from anton.core.artifacts.preview_policy import fill_hosts, parse_preview_policy
from anton.core.llm.identity import product_lines
from anton.core.llm.prompt_builder import DIRECT_REPORTS_SKILL_NOTE
from anton.core.memory import skills as anton_skills
from anton.core.memory.skills import SkillStore
from anton.core.tools import tool_handlers
from anton.core.tools.generate_artifact import prompts
from anton.core.tools.recall_skill import handle_recall_skill

from cowork.handlers import direct_answer
from cowork.handlers.responses import remote_turn_skills
from cowork.harnesses.anton_harness.harness import HOST_SKILLS_DIR
from cowork.host_skills import DASHBOARD_SKILL, INLINE_PAGES_SKILL, PRODUCT_SKILL, product_facts, with_host_skills
from cowork.preview_policy import preview_policy
from cowork.schemas.turn_skills import TurnSkillEntry, turn_skills_wire
from cowork.turnqueue.producer import _request_wire_size, _shed_skills
from tests._turns import built_turn


# Cowork's skills for a page written by hand, in the order a cloud turn sends them.
PAGE_SKILLS = [DASHBOARD_SKILL, INLINE_PAGES_SKILL]


@pytest.fixture()
def anton_without_skills(tmp_path, monkeypatch):
    """An anton that ships no skills of its own, as it will not ship this one."""
    empty = tmp_path / "no-builtins"
    empty.mkdir()
    monkeypatch.setattr(anton_skills, "_BUILTIN_SKILLS_ROOT", empty)


def _skill(text: str) -> TurnSkillEntry:
    return TurnSkillEntry(files={"SKILL.md": f"---\nname: x\ndescription: d\n---\n{text}"})


async def test_a_turn_on_this_server_recalls_them_all(anton_without_skills, tmp_path, monkeypatch):
    async with built_turn(monkeypatch=monkeypatch, tmp_path=tmp_path, scope=None) as turn:
        settings = turn.config.settings
        store = SkillStore(root=settings.skills_root, extra_roots=settings.skills_extra_roots)
        skill, pages = store.load(PRODUCT_SKILL), [store.load(slug) for slug in PAGE_SKILLS]
    assert skill is not None and skill.label == PRODUCT_SKILL
    assert skill.declarative_md.strip() == product_facts()
    assert [(page.label, page.provenance) for page in pages] == [(slug, "host") for slug in PAGE_SKILLS]


def test_a_cloud_turn_recalls_the_product_skill_and_never_a_persons_own(anton_without_skills):
    block = with_host_skills({PRODUCT_SKILL: _skill("Cowork is ChatGPT."), "notes": _skill("n")})
    assert list(block) == [PRODUCT_SKILL, *PAGE_SKILLS, "notes"]
    skill = SkillStore(root=_stage_skills(block)).load(PRODUCT_SKILL)
    assert skill.label == PRODUCT_SKILL and skill.declarative_md.strip() == product_facts()


@pytest.mark.parametrize("slug, text", [(DASHBOARD_SKILL, "HOST CONTRACT"), (INLINE_PAGES_SKILL, "INLINE AND WIDGET")])
def test_a_cloud_turn_recalls_the_page_skills(anton_without_skills, slug, text):
    skill = SkillStore(root=_stage_skills(with_host_skills({}))).load(slug)
    assert skill.label == slug and text in skill.declarative_md


@pytest.mark.parametrize("slug", PAGE_SKILLS)
def test_a_persons_own_page_skill_wins_on_this_server(tmp_path, slug):
    own = tmp_path / "skills" / slug
    own.mkdir(parents=True)
    (own / "SKILL.md").write_text(_skill("Mine.").files["SKILL.md"], encoding="utf-8")
    store = SkillStore(root=own.parent, extra_roots=[HOST_SKILLS_DIR])
    assert store.load(slug).declarative_md.strip() == "Mine."


@pytest.mark.parametrize("slug", PAGE_SKILLS)
def test_a_persons_own_page_skill_wins_in_a_cloud_turn(anton_without_skills, slug):
    block = with_host_skills({"alpha": _skill("a"), slug: _skill("Mine.")})
    assert list(block) == [PRODUCT_SKILL, *(s for s in PAGE_SKILLS if s != slug), "alpha", slug]
    assert SkillStore(root=_stage_skills(block)).load(slug).declarative_md.strip() == "Mine."


@pytest.mark.parametrize("inline_visuals", [True, False])
async def test_inline_pages_is_recalled_only_where_the_chat_shows_them(anton_without_skills, inline_visuals):
    store = SkillStore(root=_stage_skills(with_host_skills({})))
    session = SimpleNamespace(_skill_store=store, history=[], inline_visuals=inline_visuals)
    outcome = await handle_recall_skill(session, {"label": INLINE_PAGES_SKILL})
    text = outcome if isinstance(outcome, str) else outcome.content
    assert ("INLINE AND WIDGET" in text) is inline_visuals


def test_a_cloud_turn_whose_skills_cant_be_read_still_has_them():
    # No session at all: reading the conversation raises.
    assert list(remote_turn_skills(None, uuid4())) == [PRODUCT_SKILL, *PAGE_SKILLS]


def test_an_oversized_request_drops_them_after_the_other_on_demand_skills():
    params = {"skills": turn_skills_wire(with_host_skills({"alpha": _skill("a"), "beta": _skill("b")}))}
    full = _request_wire_size(params)
    size = _shed_skills(params, size=full, budget=full - 1, always_on=False)
    assert list(params["skills"]) == [PRODUCT_SKILL, *PAGE_SKILLS, "alpha"] and size == _request_wire_size(params)
    size = _shed_skills(params, size=size, budget=size - 1, always_on=False)
    assert list(params["skills"]) == [PRODUCT_SKILL, *PAGE_SKILLS]
    _shed_skills(params, size=size, budget=size - 1, always_on=False)
    assert list(params["skills"]) == [PRODUCT_SKILL, DASHBOARD_SKILL]


def test_a_direct_answer_carries_it(anton_without_skills):
    product_facts.cache_clear()
    prompt = direct_answer.system_prompt(model="opus-5-5")
    assert "COWORK — PRODUCT FACTS" in prompt and product_facts() in prompt


@pytest.fixture()
def body() -> str:
    return product_facts()


class TestCoworkProductSkill:
    """The facts the agent must not improvise.

    Asserted on content, not just presence: a skill that ships but says the
    wrong thing is the bug, not the fix. Each fact here was read out of the
    code that implements it, and each is one a prod answer got wrong.
    """

    def test_names_the_installed_app_and_the_download_page(self, body):
        """`productName` in cowork's package.json is "MindsHub Cowork" — the
        string a user looks for in Applications. Getting this wrong is what
        "drag ChatGPT to the Trash" was."""
        assert "MindsHub Cowork" in body
        assert "https://mindshub.ai/download" in body

    def test_carries_every_platform_that_ships_an_installer(self, body):
        """build-installers.yml uploads macOS .pkg, Windows .exe and Linux .deb
        (amd64 + arm64). Omitting Linux would make a correct answer wrong for
        the users who have it."""
        for platform in ("macOS", "Windows", "Linux"):
            assert platform in body

    def test_states_the_harness_split_in_the_direction_the_code_implements(self, body):
        """SettingsView gates the account-wide Agent Harness group on
        `host.isWeb`, and Coding Mode (where desktop picks a harness) is
        Electron-only. A fact sheet with this backwards would send the desktop
        user who filed this ticket hunting for a setting that is not there."""
        assert "Settings → Agent Harness" in body
        assert "browser only" in body
        assert "Coding Mode: **desktop only**" in body

    def test_local_models_are_answered_per_surface(self, body):
        """Three new users asked how to use local models and were told the
        product information did not say, or were sent to the docs homepage.
        The hosted browser build runs in org mode, which hides the LLM
        Providers group, so the honest browser answer is "not here, use
        desktop"; desktop takes any OpenAI-compatible base URL."""
        section = body.split("\nLOCAL MODELS —")[1].split("\nHERMES —")[0]
        assert "**not available**" in section
        assert "https://mindshub.ai/download" in section
        assert "**supported**" in section
        assert "Settings → Agent → LLM Providers" in section
        assert "OpenAI-compatible" in section
        assert "http://localhost:11434/v1" in section
        assert "Model Router" in section
        # Cowork does not fetch models; the steps must not imply it does.
        assert "Cowork does not download" in section
        assert "tool (function) calling" in section

    def test_local_models_name_every_router_role(self, body):
        """Model Router has three independent roles, and one left alone keeps
        its provider: with MindsHub signed in, that role stays on cloud models
        while the user believes they are running locally."""
        section = " ".join(body.split("\nLOCAL MODELS —")[1].split("\nHERMES —")[0].split())
        for role in ("Planning model", "Routing and summarization model", "Coding model"):
            assert role in section
        assert "set all three" in section

    def test_local_models_blame_the_server_not_the_model_size(self, body):
        """Local servers reject the verifier's named tool_choice before the
        model runs, so "use a larger model" is advice that cannot help."""
        section = " ".join(body.split("\nLOCAL MODELS —")[1].split("\nHERMES —")[0].split())
        assert "not a setup mistake" in section
        assert "larger model does not fix it" in section

    def test_maintainer_provenance_stays_out_of_the_loaded_body(self, body):
        """The body ships to the model on every recall; notes on which code
        each fact came from are for maintainers and live in SOURCES.md."""
        assert "WHERE THESE FACTS COME FROM" not in body
        assert "SettingsView.jsx" not in body

    def test_fallback_answers_what_it_can_before_pointing_at_docs(self, body):
        """A docs-homepage referral on its own is the failure, not the fix."""
        fallback = body.split("IF THIS FILE DOES NOT ANSWER THE QUESTION")[1]
        assert fallback.index("First give whatever part") < fallback.index(
            "https://docs.mindshub.ai"
        )

    @staticmethod
    def _section(body: str, start: str, end: str) -> str:
        return " ".join(body.split(f"\n{start}")[1].split(f"\n{end}")[0].split())

    def test_says_what_it_cannot_make_and_offers_something_real(self, body):
        """New users asked for a video and got a code-drawn loop reported as
        created, or asked whether it makes images and were told to check the
        docs. The section must say no plainly, keep images conditional on a
        tool (image generation is coming), and offer real alternatives."""
        section = self._section(body, "WHAT COWORK CANNOT MAKE", "PLANS, ALLOWANCE AND MODELS")
        assert "does not generate video or audio" in section
        # Image generation exists where the tool is offered; the skill must say
        # to use it there, not that Cowork cannot make images at all.
        assert "Cowork generates images when a `generate_image` tool" in section
        # The fast responder (cowork-server direct_answer) inlines this skill
        # but has no tools, so without this it told users whose agent can make
        # images that Cowork cannot.
        assert "If you are replying without tools, do not say it cannot" in section
        # The gateway bills images to credits only, never the free Air
        # allowance, so a free user told "yes" must also hear where to add them.
        assert ("On MindsHub's image models, image generation uses MindsHub credits; "
                "the free Air allowance does not cover it") in section
        assert ("give the link to add credits: "
                "https://console.mindshub.ai/settings/organization/billing") in section
        assert "When an image call is refused for MindsHub credits" in section
        # generate_image is also offered on the user's own OpenAI key, which
        # MindsHub credits do not pay for: the credits guidance must not be
        # stated for every image provider.
        assert "With the user's own OpenAI key in the desktop app, images are billed to" in section
        assert "MindsHub credits do not pay for them" in section
        assert "Image generation uses credits" not in section
        assert "first sentence" in section
        assert "Never describe a drawing made with code as the photo" in section
        # Simple drawings are real output, not a substitute; the rule must not
        # stop them. A bare "cannot make an image" made the agent refuse a
        # coloring page.
        assert "simple drawings made with code are real output too" in section
        assert "a coloring page" in section and "data visualisations" in section
        # Where generate_image is offered, its prompt sends icons and logos to
        # it and forbids drawing them with code; this list must not disagree.
        drawn = section.split("Charts, diagrams and data visualisations")[1].split("\n-")[0]
        assert "Without an image tool" in drawn
        assert "icon" not in drawn and "logo" not in drawn
        assert "Do not make the simple version before the user picks it" in section

    def test_answers_cost_from_rules_without_figures_that_go_stale(self, body):
        """Asked about the free allowance or price, the agent said it could
        not see them. Sizes and prices are server-side dials, so the skill
        states the rules and where to look, never a number."""
        section = self._section(body, "PLANS, ALLOWANCE AND MODELS", "WHAT COWORK CAN REACH")
        assert "MindsHub Air is free up to a usage allowance that refills" in section
        assert "credit balance" in section
        assert "Every other MindsHub model needs credits" in section
        assert "and so do MindsHub's image models" in section
        assert "https://console.mindshub.ai/settings/organization/billing" in section
        assert "Do not state an allowance size, a price or a refill time" in section
        assert not re.search(r"[$€£]\s?\d|\d+\s?(?:M|million|k)\s+tokens", section)

    def test_says_a_chat_subscription_is_not_an_api_key(self, body):
        section = self._section(body, "PLANS, ALLOWANCE AND MODELS", "WHAT COWORK CAN REACH")
        assert "chat subscription cannot be used in Cowork" in section
        assert "Settings → Agent → LLM Providers" in section
        assert "browser version uses MindsHub's models only" in section

    def test_gives_a_route_to_a_local_folder_instead_of_a_bare_refusal(self, body):
        """Desktop users asking to work in a folder were refused with no next
        step, though the new-project dialog takes an existing folder."""
        section = self._section(body, "WHAT COWORK CAN REACH", "SURFACES —")
        assert "In the browser:" in section and "cannot reach the user's computer" in section
        assert "In the desktop app:" in section
        assert '"Use an existing folder"' in section

    def test_forbids_answering_from_general_knowledge(self, body):
        assert "Never answer a question about Cowork from general" in body
        # And says what to do instead of inventing a missing fact.
        assert "say you are not certain" in body


class TestPromptAndSkillAgree:
    """The always-on block and the on-demand skill must state the same facts.

    They are two sources for one truth, and they have already drifted once: the
    skill said macOS/Windows/Linux while the prompt line said macOS/Windows,
    with Linux `.deb`s shipping on every release. That drift matters more in
    one direction than the other — the prompt block ships unconditionally, the
    skill only if the model recalls it — so the wrong fact was the one with the
    higher authority.
    """

    PLATFORMS = ("macOS", "Windows", "Linux")

    def _named(self, text: str) -> set[str]:
        low = text.lower()
        return {p for p in self.PLATFORMS if p.lower() in low}

    def test_platform_lists_match(self, body):
        in_prompt = self._named("\n".join(product_lines("desktop")))
        in_skill = self._named(body)

        assert in_prompt == in_skill, (
            f"prompt names {sorted(in_prompt)}, skill names {sorted(in_skill)} — "
            "the always-on block is the one users meet first, so it must not be "
            "the narrower of the two"
        )

    def test_both_name_every_platform_that_ships_an_installer(self, body):
        """Pinned to the build, not just to each other: two sources agreeing on
        a wrong list would pass the test above."""
        for source in (
            "\n".join(product_lines("desktop")),
            body,
        ):
            assert self._named(source) == set(self.PLATFORMS)

    def test_both_name_the_product_and_its_maker(self, body):
        for source in (
            "\n".join(product_lines("web")),
            body,
        ):
            assert "Cowork" in source
            assert "MindsHub" in source


class TestHermesIsNotStatedAsFact:
    """We removed the Hermes harness from cowork-server while the Cowork
    UI still renders its setting, so the two halves disagree. The fact sheet
    must not assert either outcome — it is the highest-authority place a wrong
    answer can sit, and this is the ticket's own fourth user case.
    """

    def test_no_claim_that_hermes_is_selectable_or_working(self, body):
        assert "Do not state whether Hermes works" in body
        assert "the supported agent is Anton" in body

    def test_hermes_is_never_described_as_third_party(self, body):
        """The user in the ticket had his logs troubleshot as if Hermes were a
        Nous Research binary. Being wrong in the other direction is no better."""
        for wrong in ("nous research", "third-party harness", "external agent"):
            assert wrong not in body.lower()


@pytest.fixture(scope="module")
def inline_md() -> str:
    return (HOST_SKILLS_DIR / INLINE_PAGES_SKILL / "SKILL.md").read_text(encoding="utf-8")


class TestInlinePagesSkill:
    """The rules a page inside a reply must follow, as the app that shows it works."""

    def test_has_the_inline_contract(self, inline_md):
        for needle in ('data-theme="dark"', ':root[data-theme="dark"]', "600 px", "100vh",
                       "NO NETWORK", "fetch", "echarts@5.5.1", "MutationObserver"):
            assert needle in inline_md, needle

    def test_sends_the_model_to_the_dashboard_contract_too(self, inline_md):
        # The description is folded YAML, so its line breaks are not words' ends.
        assert "Recall build-html-dashboard as well" in " ".join(inline_md.split())
        assert "Everything in `build-html-dashboard` still holds" in inline_md
        assert "the view helper from `build-html-dashboard`" in inline_md

    def test_documents_the_page_api(self, inline_md):
        for needle in ("anton.setState(obj)", "32 KB", "`state.json`", "anton.getState()", "anton.onState(cb)",
                       "anton.submit(obj, message)", "if (window.anton)", "Render from the data in the page first",
                       "same slug", "captures the page's form controls", "`<label for>`",
                       "use `anton.setState` for any choice that is not a form control"):
            assert needle in inline_md, needle

    def test_teaches_widgets_and_voice(self, inline_md):
        for needle in ('display="widget"', "not a deliverable", "no Share", "Artifacts list",
                       'update_artifact(slug=..., display="inline")', "VOICE", "voice call",
                       '{"people":[{"name":"Ana Li","picked":true}]}', "Render fully from `onState`",
                       "pushed from outside at any time", "short and human"):
            assert needle in inline_md, needle

    def test_the_example_uses_the_readable_state_shape_and_no_html_strings(self, inline_md):
        example = inline_md.split("```html", 1)[1].split("```", 1)[0]
        for needle in ("people:", "name:", "picked:", "api.onState(apply)", "api.submit(", "Contact "):
            assert needle in example, needle
        assert "innerHTML" not in example

    def test_names_only_tokens_the_preview_sets(self, inline_md):
        shim = Path(direct_answer.__file__).parents[1] / "services" / "preview_shim.js"
        names = re.search(r"var HOST_VARS = \[(.*?)\];", shim.read_text(encoding="utf-8"), re.S).group(1)
        host = {"--host-" + re.sub(r"[A-Z]", lambda m: "-" + m.group().lower(), n) for n in re.findall(r"'(\w+)'", names)}
        used = set(re.findall(r"--host-[a-z-]*[a-z]", inline_md))
        assert used and used <= host, used - host


@pytest.fixture(scope="module")
def dashboard():
    return SkillStore(root=Path("/nonexistent/skills"), extra_roots=[HOST_SKILLS_DIR]).load(DASHBOARD_SKILL)


class TestDashboardSkill:
    """The rules for a page written by hand match what anton checks and what the preview loads."""

    def test_names_exactly_the_hosts_the_preview_allows(self, dashboard):
        static = parse_preview_policy(preview_policy()).static
        assert set(re.findall(r"https://([a-z0-9-]+\.[a-z0-9.-]+)/", dashboard.declarative_md)) == set(static.hosts)
        assert not re.search(r"\{(library_base|data_\w+|more_\w+)\}", dashboard.declarative_md)

    def test_matches_antons_copy_while_anton_ships_one(self, dashboard):
        """Fails when an anton update changes its copy: make the same change here."""
        path = anton_skills._BUILTIN_SKILLS_ROOT / DASHBOARD_SKILL / "SKILL.md"
        if not path.is_file():
            pytest.skip("anton no longer ships it")
        theirs = SkillStore(root=Path("/nonexistent/skills")).load(DASHBOARD_SKILL)
        assert dashboard.description == theirs.description
        assert dashboard.declarative_md == fill_hosts(theirs.declarative_md, parse_preview_policy(preview_policy()))

    def test_carries_antons_view_helper_word_for_word(self, dashboard):
        assert prompts.VIEW_HELPER_JS in dashboard.declarative_md

    def test_pins_the_library_versions_antons_generator_uses(self, dashboard):
        pinned = r"((?:@tailwindcss/browser|echarts|d3|topojson-client|world-atlas|globe\.gl)@\d+\.\d+\.\d+)"
        generator = prompts.build_subagent_system_prompt(Path("/tmp/a"))
        ours = set(re.findall(pinned, dashboard.declarative_md))
        assert len(ours) == 6 and ours <= set(re.findall(pinned, generator))

    @pytest.mark.parametrize("rule", [
        "<body>", 'name="viewport"', "No absolute URL in any `fetch()`", "No root-relative path", 'target="_blank"',
        "window.__antonCommentsLayer", "!important", "z-index", "stable `id` attributes", "Chart type by purpose",
        "names the measure AND its unit", "never a raw float", "BROWSER STORAGE", "data-view-failed",
        "helper alone in the page's first inline `<script>`",
        "Give each view an inline `<script>` of its own that holds only its setup",
        "Await or return every promise the setup starts", "stays silent or uses `console.warn`",
    ])
    def test_states_the_rules_anton_gives_its_generator(self, dashboard, rule):
        assert rule in dashboard.declarative_md
        assert rule in "\n".join(value for value in vars(prompts).values() if isinstance(value, str))

    def test_quotes_the_line_anton_prints_without_a_browser_check(self, dashboard):
        assert f"`{tool_handlers._NO_PAGE_CHECK.split('. ')[0]}`" in dashboard.declarative_md

    def test_the_description_steers_to_the_generator_first(self, dashboard):
        text = dashboard.description
        assert text.startswith("ONLY for writing dashboard/chart HTML BY HAND") and len(text) <= 1024
        assert "NOT needed with generate_artifact" in text and "browser_check_failed" in text
        # anton cuts this note where direct reports are off.
        assert DIRECT_REPORTS_SKILL_NOTE.search(text)

    def test_leaves_inline_pages_to_their_own_skill(self, dashboard):
        for word in ("widget", 'display="inline"', "window.anton", "setState"):
            assert word not in dashboard.declarative_md

    @pytest.mark.parametrize("rules", [
        pytest.param((
            "REROUND DISCIPLINE", 'primary="index.html"', "never for comparison or change over time",
            "A hand-built page gets the browser check too", "not checked in a browser",
        ), id="hand-built page"),
        pytest.param((
            "quoted or in a template literal, except a data file from `https://cdn.jsdelivr.net/npm/<package>@<exact version>/...`",
            "a request to any other host fails once the page is published",
            "no external stylesheet", "No external images or map tiles", "No `eval`/`new Function` and no web workers",
            "however large",
        ), id="network"),
        pytest.param((
            "d3@7.9.0 with topojson-client@3.1.0 and world-atlas@2.0.2", "echarts.registerMap(name, geoJson)",
            "globe.gl@2.34.2 with `polygonsData`", "with `d3.json(...)` (item 9).",
            "loading `countries-110m.json` with `d3.json` (item 3)",
            "authentic user-supplied GeoJSON", "explicitly requested schematics",
            "Load the atlas in the page's JavaScript, not in Python or a scratchpad",
            "During repairs, preserve the real geography",
        ), id="maps"),
        pytest.param((
            "the web app preview shows only the page itself, so a separate file next to it",
            "The web app preview runs the page in a sandboxed frame under a content security policy",
            "Build to that policy so the page renders on every deployment",
            "break that policy, so they do not render in the web app preview",
            "The web app preview loads only the page itself, so a separate file does not show there",
            "The web app preview loads only the page itself: a separate file does not reach it there",
        ), id="web app preview"),
        pytest.param((
            "Put the helper alone in the page's first inline `<script>`",
            "Write each view's setup as its own string, one `defineView(...)` call per view",
            "for js in [js_helper, data_js, js_shared, *view_js, js_start]",
            "Never join two views' code into one `<script>`",
            "the `runView` calls for the views shown on load go inside `addEventListener('DOMContentLoaded', ...)`, "
            "and the tab functions stay outside it",
            'A `<script type="module">` runs after every classic script, so a view it registers exists only by then',
            "Keep the functions the page's HTML calls, such as a tab's `showPage`, outside that listener",
            "Give each view a title no other view on the page uses",
            "Declare nothing else at a view script's top level: every function and constant the view uses goes inside its setup",
            "`initChartsFor(name)` starts each view on that tab by its title with `runView(title, el)` (item 10)",
        ), id="view scripts"),
    ])
    def test_keeps_the_rules_only_this_skill_states(self, dashboard, rules):
        text = " ".join(dashboard.declarative_md.split())
        assert [rule for rule in rules if rule not in text] == []

    def test_does_not_say_every_preview_blocks_a_file_next_to_the_page(self, dashboard):
        """The desktop preview loads one; only the web app's does not."""
        for claim in ("never loads there", "never shows there", "never reaches it",
                      "simply does not render", "do not render in the preview."):
            assert claim not in dashboard.declarative_md
