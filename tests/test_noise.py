from ml_project.noise import DRONE


def test_drone_recordings_are_not_used_as_noise():
    for s in ("My Drone flying", "quad copter", "DJI Mavic", "quadcopter.wav", "UAV pass"):
        assert DRONE.search(s), s
    for s in ("chainsaw", "adrone", "helicopter landing", "engine idle"):
        assert not DRONE.search(s), s
