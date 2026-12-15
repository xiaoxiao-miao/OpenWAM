"""Native instructions stay intact when a sentence contains commas."""

from open_wam.data.mixed_video_manifest import _parse_tasks


def test_plain_instruction_keeps_commas() -> None:
    row = {
        "task": "Arrange the numbers in ascending order, and place them on the pad.",
    }
    assert _parse_tasks(row) == (
        "Arrange the numbers in ascending order, and place them on the pad.",
    )


def test_explicit_separators_still_split_multiple_instructions() -> None:
    row = {"tasks": "pick the mug | place the mug"}
    assert _parse_tasks(row) == ("pick the mug", "place the mug")
    assert _parse_tasks({"language": "open the drawer; close the drawer"}) == (
        "open the drawer",
        "close the drawer",
    )


def test_plain_instruction_keeps_quotation_marks() -> None:
    row = {"task": 'Arrange the letters to spell "RoboDojo" in a row.'}
    assert _parse_tasks(row) == (
        'Arrange the letters to spell "RoboDojo" in a row.',
    )


def test_bracketed_quoted_list_keeps_commas_inside_one_instruction() -> None:
    row = {
        "tasks": '["Arrange the numbers, and place them on the pad.", "stack the blocks"]',
    }
    assert _parse_tasks(row) == (
        "Arrange the numbers, and place them on the pad.",
        "stack the blocks",
    )
