from ml_project import extra


def test_speech_recordings_are_skipped():
    base = "X4_D2_MAVIC3/OLYMPUSLS11/x4_d2_mavic3_10m_5m_230315_0071"
    assert extra.parse(base + ".WAV") == (2, "mavic3", 10, 5)
    assert extra.parse(base + "_sekwencja.WAV") is None
    assert extra.parse("X4_D2_MAVIC3/licencja.html") is None


def test_every_polish_drone_has_a_place():
    assert set(extra.PLACE) == set(range(1, 18))
