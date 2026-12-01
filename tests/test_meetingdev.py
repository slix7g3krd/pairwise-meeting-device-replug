import pytest
import cross.meetingdev as mod

CASES = [
    ("mtd_callback_generation", (1,)),
    ("mtd_rational_resample", (1,)),
    ("mtd_subtitle_rebase", (1,)),
    ("mtd_framerate_recover", (1,)),
    ("mtd_room_rejoin", (1,)),
    ("mtd_member_identity", (1,)),
    ("load_meetingdev", (1,)),
    ("build_meetingdev", (1,)),
    ("render_meetingdev", (1,)),
    ("validate_meetingdev", (1,)),
    ("metrics_meetingdev", (1,)),
    ("audit_meetingdev", (1,)),
    ("fallback_meetingdev", (1,)),
    ("determinism_meetingdev", (1,)),
    ("replay_meetingdev", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
