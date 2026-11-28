"""Independent all-task Harness entry; defer training imports until train is called."""
TASKS=('classification','regression')
def train(rnd):
    from zhixun.contest_next_runtime import train as run
    return run(rnd)
def predict(sample,model_dir):
    from zhixun.prediction_runtime import predict as run
    return run(sample,model_dir)
__all__=['TASKS','predict','train']
