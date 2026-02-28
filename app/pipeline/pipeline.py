from app.vision.yolo_detector import YOLODetector
from app.vision.clip_encoder import CLIPEncoder
from app.llm.reasoning import ReasoningEngine


class VisionLLMPipeline:
    def __init__(self):
        self.detector = YOLODetector()
        self.clip = CLIPEncoder()
        self.reasoner = ReasoningEngine()

    def run(self, image_path):
        # Step 1: Object detection
        vision_data = self.detector.detect(image_path)

        # Step 2: Scene understanding
        scene_data = self.clip.get_scene(image_path)

        # Step 3: Reasoning
        decision = self.reasoner.analyze(vision_data, scene_data)

        return {
            "vision": vision_data,
            "scene": scene_data,
            "decision": decision
        }