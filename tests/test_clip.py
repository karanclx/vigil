from app.vision.clip_encoder import CLIPEncoder

clip_model = CLIPEncoder()

result = clip_model.get_scene("data/images/test.jpg")

print("Scene:")
print(result)