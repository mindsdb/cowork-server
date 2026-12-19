from pathlib import Path

from cowork.factory.git_worktree_list import checked_out_branches, worktree_folders


def test_the_listing_gives_each_folder_as_a_path_and_each_branch_its_folders():
    listing = (
        "worktree C:/repos/api\0HEAD 1111\0branch refs/heads/main\0\0"
        "worktree C:/close-guards/key/checkout\0HEAD 2222\0branch refs/heads/factory-test\0locked\0\0"
        "worktree C:/detached\nname\0HEAD 3333\0detached\0\0"
    )
    assert worktree_folders(listing) == {Path("C:/repos/api"), Path("C:/close-guards/key/checkout"), Path("C:/detached\nname")}
    assert checked_out_branches(listing) == {"main": [Path("C:/repos/api")], "factory-test": [Path("C:/close-guards/key/checkout")]}
