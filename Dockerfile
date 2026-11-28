FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src:/opt/contest-sdk \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BASELINE_CPU_THREADS=1 \
    DRIFTGUARD_A_GAIN_CALIBRATION=1 DRIFTGUARD_A_CLASS_RISK_VETO=0 DRIFTGUARD_A_READOUT_MEMORY=0 DRIFTGUARD_COMPACT_POLICY_CONTEXT=1 DRIFTGUARD_A_GROUPED_GAIN=0 DRIFTGUARD_B_FAILURE_SAFETY=1 DRIFTGUARD_C_RISK_READOUT=1 \
    DRIFTGUARD_C_EARLY_BOUNDED=0 DRIFTGUARD_C_HEAD_AWARE=0 DRIFTGUARD_C_JOINT_REFRESH=0 \
    DRIFTGUARD_C_READOUT_END_ONLY=0 DRIFTGUARD_C_CONFIRMED_SHADOW=0 \
    DRIFTGUARD_C_GENERALIZATION_READOUT=1 DRIFTGUARD_C_CONTROL_RISK_ENVELOPE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-runtime.txt /app/requirements-runtime.txt
RUN python -m pip install --no-cache-dir -r requirements-runtime.txt
COPY submission/official_sdk_1_0_2/ /opt/contest-sdk/
COPY src/ /app/src/
COPY harness.py contest_submission.py /app/
USER 65534:65534
ENTRYPOINT ["python3", "/app/harness.py"]
CMD ["describe"]
