class TemporalGroundingPrompts:
    TEMPLATE_STAGE2 = '''To accurately pinpoint the event "[EVENT]" in the video, determine the precise time period of the event. Output your thought process within the <think> </think> tags,
    including analysis with either specific timestamps (xx.xx) or time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags. Then, provide the start and end times (in
    seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: 12.54 to 17.83.'''

    # TEMPLATE_STAGE2 = '''To accurately pinpoint the event "[EVENT]" in the video, determine the precise time period of the event. Output your thought process within the <think> </think> tags.
    # Then, provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: 12.54 to 17.83.'''


    # TEMPLATE_STAGE1 = """To accurately pinpoint the event "[EVENT]" in the video, determine the precise time period of the event.

    # Provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: <answer> "12.54 to 17.83" </answer>."""

    TEMPLATE_STAGE1 = """To accurately pinpoint the event "[EVENT]" in the video, determine the precise time period of the event.
    Provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: 12.54 to 17.83."""

    # Split version for prompt_split experiments (text-video-text layout)
    TEMPLATE_STAGE1_PART1 = """To accurately pinpoint the event "[EVENT]" in the video, determine the precise time period of the event."""
    TEMPLATE_STAGE1_PART2 = """Provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: 12.54 to 17.83."""
