from app.llm.reasoning import ReasoningEngine

engine = ReasoningEngine()

vision_data = {
    "objects": ["car", "person"],
    "counts": {"car": 8, "person": 2}
}

scene_data = {
    "scene": "street",
    "confidence": 0.87
}

result = engine.analyze(vision_data, scene_data)

print("Decision:")
print(result)