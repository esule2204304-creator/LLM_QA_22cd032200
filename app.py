"""
LLM Q&A Web GUI Application
Flask-based web interface for the Q&A system
"""

from flask import Flask, render_template, request, jsonify
import os
import string
import requests
from typing import Dict, Any


app = Flask(__name__)


class QuestionProcessor:
    """Handles preprocessing of user questions."""
    
    @staticmethod
    def preprocess(question: str) -> str:
        """Apply basic preprocessing to the question."""
        processed = question.lower()
        processed = ' '.join(processed.split())
        translator = str.maketrans('', '', string.punctuation.replace('?', ''))
        processed = processed.translate(translator)
        return processed.strip()


class LLMAPIClient:
    """Handles communication with the LLM API."""
    
    def __init__(self):
        """Initialize the LLM API client."""
        self.api_key = os.getenv("HUGGINGFACE_API_KEY")
        self.model = "google/flan-t5-large"
        self.base_url = f"https://api-inference.huggingface.co/models/{self.model}"
    
    def send_question(self, question: str) -> Dict[str, Any]:
        """Send the question to the LLM API and return the response."""
        if not self.api_key:
            return {
                "success": False,
                "error": "API key not configured. Please set HUGGINGFACE_API_KEY environment variable."
            }
        
        prompt = f"Answer this question: {question}"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 256,
                "temperature": 0.7
            }
        }
        
        try:
            response = requests.post(
                self.base_url,
                headers=headers,
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            
            if isinstance(result, list) and len(result) > 0:
                answer = result[0].get('generated_text', '')
            elif isinstance(result, dict):
                answer = result.get('generated_text', result.get('error', 'No response'))
            else:
                answer = str(result)
            
            return {
                "success": True,
                "answer": answer.strip()
            }
            
        except requests.exceptions.Timeout:
            return {
                "success": False,
                "error": "Request timed out. The model is loading, please wait 30 seconds and try again."
            }
        except requests.exceptions.RequestException as e:
            return {
                "success": False,
                "error": f"Failed to connect to API: {str(e)}"
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"An error occurred: {str(e)}"
            }


# Initialize processor and client
processor = QuestionProcessor()
client = LLMAPIClient()


@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')


@app.route('/ask', methods=['POST'])
def ask_question():
    """Handle question submission from the web interface."""
    try:
        data = request.get_json()
        question = data.get('question', '').strip()
        
        if not question:
            return jsonify({
                "success": False,
                "error": "Please enter a valid question."
            }), 400
        
        processed_question = processor.preprocess(question)
        result = client.send_question(question)
        
        if result["success"]:
            return jsonify({
                "success": True,
                "original_question": question,
                "processed_question": processed_question,
                "answer": result["answer"]
            })
        else:
            return jsonify({
                "success": False,
                "error": result["error"]
            }), 500
            
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Server error: {str(e)}"
        }), 500


@app.route('/health')
def health_check():
    """Health check endpoint for deployment."""
    return jsonify({"status": "healthy"}), 200


if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=Fal