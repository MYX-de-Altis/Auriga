"""RoboCasa object_table: find objects by the model's own labels in one camera image and measure them in 3-D.

The tool receives one owner-bound callback, ``read(arguments, correlation)`` (bound by Workbench to
``perception.external.robocasa_object_table.handle`` on the run's Harness); it cannot execute, observe or read
arbitrary artifacts. It is read-only for the actor and program roles and is available only while the RoboCasa worker
declares ``capabilities.object_table.available`` (``robocasa.object_table``). Calls run in arrival order
(``ToolSpec.parallel`` False): they share one SAM request slot and the run's result memo.

The text states every bound in its field and names exactly the run's cameras in their order. The technical-report
condition (``report_texts``: robocasa.legacy_observation_contract) publishes the v1 package's frozen definition instead
(``robocasa_report_tools.json``, robocasa.py report_definition), byte for byte, with the same handler.
"""
from ....perception.external.robocasa_object_table import (MAX_LABEL_CHARS, MAX_LABELS, MAX_PER_LABEL_DEFAULT,
                                                            MAX_PER_LABEL_RANGE, SCORE_THRESHOLD_DEFAULT,
                                                            SCORE_THRESHOLD_RANGE, SELF_EXCLUSION_DEFAULT_M)
from ....robot.backends.robocasa.object_lift import RING_PX_DEFAULT, RING_PX_RANGE, SELF_EXCLUSION_RANGE_M
from ..registry import ToolSpec
from .robocasa import DATA_SCHEMA, DEFAULT_CAMERA, REPORT_CAMERAS, camera_list, report_definition

# The tool description (the camera list is the schema's).
CURRENT_DESCRIPTION = (
    "Find objects by name in one camera image and measure them in 3-D. Each of your labels (noun phrases you choose, "
    "e.g. 'red mug', 'cabinet door handle') is segmented by SAM 3.1 on the stored RGB of that observation, and every mask "
    "is lifted to world metres with the recorded world points of its own pixels from the same sim_step (the visible "
    "surface only: occluded parts are missing, robot pixels within self_exclusion_m of the robot's collision boxes are "
    "dropped). Rows, highest mask_score first, ids o1..oN per call: centre_m (median xyz), top_z/bottom_z (p98/p2 of the "
    "visible z), length/width (p98-p2 spans along the horizontal principal axes) and yaw_deg (major axis heading in world "
    "xy, (-90, 90]), ring_z_m (median z of the observed points in a ring_px band just outside the mask: the surface "
    "around it, which may be a support or a background), centroid_px (a [row, col] mask pixel whose point is part of the "
    "measurement), pixel_bbox [r0, c0, r1, c1], n_points. latest_observation is true when the segmented observation was "
    "still the latest one at reply time: only then may centroid_px be passed as target_px, because target_px is resolved "
    "on the LATEST image of the camera and after any robot motion the same pixel can show a different point; centre_m is "
    "in world metres and does not depend on later steps. labels[] reports per label found / none_above_threshold / "
    "dropped_no_points (mask has no usable world points) / omitted_over_row_cap. One overlay image shows the mask "
    "contours and ids. Read-only; does not step physics. A missing service or an observation whose world points are no "
    "longer retained returns status 'unavailable' with the reason.")


def _object_table_schema(cameras):
    label = dict(type="string", minLength=1, maxLength=MAX_LABEL_CHARS)
    label["description"] = f"One noun phrase of 1 to {MAX_LABEL_CHARS} characters."
    return dict(type="object", additionalProperties=False, required=["labels"], properties=dict(
        labels=dict(type="array", minItems=1, maxItems=MAX_LABELS, items=label,
                    description=f"1 to {MAX_LABELS} noun phrases (each 1 to {MAX_LABEL_CHARS} characters) of the "
                                "objects or fixture parts to find, chosen by you; each is a separate text prompt and "
                                "the only prompts sent."),
        camera=dict(type="string", enum=list(cameras),
                    description=f"Camera whose image is segmented: {camera_list(cameras)} "
                                f"(default {DEFAULT_CAMERA}); pixels and the overlay refer to this camera."),
        observation_id=dict(type="string", minLength=1,
                            description="Observation to segment: its observation_id, at least 1 character "
                                        "(default: the latest). Its world points must still be retained: the worker "
                                        "keeps only those of its most recently recorded states (count declared as "
                                        "capabilities.object_table.map_window_steps); an older observation returns "
                                        "status 'unavailable'."),
        score_threshold=dict(type="number", minimum=SCORE_THRESHOLD_RANGE[0], maximum=SCORE_THRESHOLD_RANGE[1],
                             description=f"Minimum SAM mask score, unitless, {SCORE_THRESHOLD_RANGE[0]:g} to "
                                         f"{SCORE_THRESHOLD_RANGE[1]:g} (default {SCORE_THRESHOLD_DEFAULT}). Lower it "
                                         "to recover faint objects at the cost of false masks."),
        max_per_label=dict(type="integer", minimum=MAX_PER_LABEL_RANGE[0], maximum=MAX_PER_LABEL_RANGE[1],
                           description=f"Most instances kept per label, {MAX_PER_LABEL_RANGE[0]} to "
                                       f"{MAX_PER_LABEL_RANGE[1]} (default {MAX_PER_LABEL_DEFAULT})."),
        ring_px=dict(type="integer", minimum=RING_PX_RANGE[0], maximum=RING_PX_RANGE[1],
                     description=f"px, {RING_PX_RANGE[0]} to {RING_PX_RANGE[1]}: width of the band around each mask "
                                 f"whose points give ring_z_m (default {RING_PX_DEFAULT})."),
        self_exclusion_m=dict(type="number", minimum=SELF_EXCLUSION_RANGE_M[0], maximum=SELF_EXCLUSION_RANGE_M[1],
                              description=f"m, {SELF_EXCLUSION_RANGE_M[0]:g} to {SELF_EXCLUSION_RANGE_M[1]:g}: mask "
                                          f"points closer than this to a robot collision box at capture are dropped "
                                          f"as robot pixels (default {SELF_EXCLUSION_DEFAULT_M}; 0 keeps only points "
                                          "outside the boxes)."),
        overlay=dict(type="boolean", description="Return the overlay image (default true).")))


def _unavailable(availability, arguments):
    declared = (availability.capabilities or {}).get("object_table") or {}
    return None if declared.get("available") is True else "backend_does_not_declare:object_table"


def make_robocasa_object_table_tool(read, *, cameras, report_texts=False):
    """The read-only object_table ToolSpec; ``read(arguments, correlation)`` returns its ToolResponse. ``cameras``
    are the run's published camera ids, in the run's order. ``report_texts`` (robocasa.legacy_observation_contract):
    the technical-report condition's frozen definition, which names that condition's cameras (REPORT_CAMERAS; other
    cameras are refused)."""
    if not callable(read):
        raise TypeError("robocasa_object_table_reader_required")

    def handler(context, arguments, correlation):
        return read(arguments, correlation)

    if report_texts:
        if sorted(cameras) != sorted(REPORT_CAMERAS):
            raise ValueError("robocasa_report_texts_require_the_report_cameras_and_world_maps")
        definition = report_definition("object_table")
    else:
        definition = dict(type="function", name="object_table", description=CURRENT_DESCRIPTION,
                          inputSchema=_object_table_schema(tuple(cameras)))
    return ToolSpec(definition, handler, frozenset({"actor", "program"}), "read", _unavailable, api_version="1.0",
                    output_schemas=dict(data=DATA_SCHEMA), parallel=False)
