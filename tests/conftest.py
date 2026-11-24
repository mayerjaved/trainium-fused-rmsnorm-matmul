import os

# The simulator defaults to trn3 when this is unset. Pin it to the chip you will
# benchmark on, so simulator results and hardware results describe the same target.
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn1")


def pytest_report_header(config):
    return f"NEURON_PLATFORM_TARGET_OVERRIDE={os.environ['NEURON_PLATFORM_TARGET_OVERRIDE']}"
