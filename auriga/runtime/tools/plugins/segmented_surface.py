"""RoboColiseum ``object_table`` 工具插件（level-4，包装 level-2 纯感知 ``segment_and_lift``）。"""
from ....core.tool_output import ToolOutput
from ....perception.depth.segmented_surface import segment_and_lift
from ..registry import ToolSpec


def make_tool(runtime):
    schema = dict(type='object', additionalProperties=False, required=['observation_id', 'camera_id', 'labels'], properties={
        'observation_id': dict(type='string', description='Saved formal RGB-D observation reference. No new frame or physical action is acquired.'),
        'camera_id': dict(type='string', description='Camera ID from that observation, normally head, hand_left, or hand_right.'),
        'labels': dict(type='array', minItems=1, maxItems=16, items=dict(type='string', minLength=1, maxLength=80),
                       description='Your visual noun phrases for SAM segmentation. The tool does not choose or invent object names.'),
        'score_threshold': dict(type='number', minimum=0, maximum=1, default=.5,
                                description='SAM match-confidence threshold, dimensionless [0,1], default 0.5. Confidence is not geometric accuracy.'),
        'max_per_label': dict(type='integer', minimum=1, maximum=10, default=5,
                              description='Maximum masks per phrase, default 5; multiple matches remain separate candidates.'),
    })

    def invoke(context, args, correlation):
        cfg = runtime.config.robocoliseum
        result = segment_and_lift(
            runtime.geometry,
            runtime.identity,
            runtime.store,
            args,
            sam_endpoint=cfg.sam_endpoint,
            sam_timeout_s=cfg.sam_timeout_s,
        )
        return ToolOutput(result).response()

    return ToolSpec(dict(type='function', name='object_table', inputSchema=schema,
        description='Segment your labels in saved RGB and measure each visible surface using that same formal depth and calibration. Read-only; missing calibration remains unavailable.'),
        invoke, frozenset({'actor', 'program'}), 'read', api_version='1.0',
        output_schemas={'data': dict(type='object', required=['status', 'physical_steps_executed'])})
