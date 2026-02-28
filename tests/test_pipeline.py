print("STARTING PIPELINE TEST")

from app.pipeline.pipeline import VisionLLMPipeline

pipeline = VisionLLMPipeline()

print("RUNNING PIPELINE...")

result = pipeline.run("data/images/test.jpg")

print("FINAL OUTPUT:")
print(result)