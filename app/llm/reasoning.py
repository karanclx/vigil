import requests
import json


class ReasoningEngine:
    def analyze(self, vision_data, scene_data):
        prompt = f"""
You are a strict security AI.

Rules:
- Return ONLY valid JSON
- Do NOT add any explanation before or after JSON
- Be concise and specific
- Base reasoning only on given data

Input:
Objects: {vision_data}
Scene: {scene_data}

Output format:

{{
  "risk_level": "low" or "medium" or "high",
  "reason": "short and specific",
  "action": "clear action"
}}
"""

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3",
                "prompt": prompt,
                "stream": False
            }
        )

        output = response.json()["response"]

        # 🔧 Extract only JSON part (important fix)
        start = output.find("{")
        end = output.rfind("}") + 1
        clean_json = output[start:end]

        try:
            return json.loads(clean_json)
        except:
            return {
                "error": "Failed to parse LLM output",
                "raw_output": output
            }