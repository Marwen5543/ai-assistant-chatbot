"""
Flan-T5 AI Assistant - Professional Chat Interface
A production-ready conversational AI application with advanced features.
"""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import gradio as gr
import warnings
from datetime import datetime
import json
import os
from typing import List, Dict, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)

# CONFIGURATION
class Config:
    """Application configuration"""
    MODEL_NAME = "google/flan-t5-base"
    MAX_TOKENS_DEFAULT = 150
    MAX_TOKENS_LIMIT = 300
    TEMPERATURE_DEFAULT = 0.7
    TOP_P_DEFAULT = 0.9
    THEME_PRIMARY = "indigo"
    THEME_SECONDARY = "purple"
    ENABLE_HISTORY = True
    ENABLE_EXPORT = True
    MAX_HISTORY_ITEMS = 100
    HISTORY_DIR = "conversations"

# MODEL MANAGER
class ModelManager:
    """Handles model and tokenizer loading"""
    
    def __init__(self, model_name: str):
        """Initialize model and tokenizer"""
        self.model_name = model_name
        print(f"🔄 Loading model: {model_name}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def generate(self, prompt: str, temperature: float, top_p: float, max_tokens: int) -> str:
        """Generate response from prompt"""
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt")
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=int(max_tokens),
                temperature=temperature,
                top_p=top_p,
                do_sample=True
            )
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return response
        except Exception as e:
            return f"❌ Generation Error: {str(e)}"

# HISTORY MANAGER
class HistoryManager:
    """Manages conversation history"""
    
    def __init__(self, max_items: int = 100):
        """Initialize history manager"""
        self.history: List[Dict] = []
        self.max_items = max_items
        self.create_history_dir()
    
    def create_history_dir(self):
        """Create conversations directory if it doesn't exist"""
        if not os.path.exists(Config.HISTORY_DIR):
            os.makedirs(Config.HISTORY_DIR)
    
    def add_exchange(self, prompt: str, response: str):
        """Add user-assistant exchange to history"""
        exchange = {
            "timestamp": datetime.now().isoformat(),
            "user": prompt,
            "assistant": response
        }
        self.history.append(exchange)
        
        # Keep only max items
        if len(self.history) > self.max_items:
            self.history.pop(0)
    
    def format_history(self) -> str:
        """Format history for display"""
        if not self.history:
            return "📭 No conversation yet. Start by entering a prompt!"
        
        formatted = "📝 **Conversation History**\n\n"
        for i, exchange in enumerate(self.history, 1):
            time = exchange["timestamp"].split("T")[1][:5]
            formatted += f"**[Turn {i}] {time}**\n"
            formatted += f"🧑 **You:** {exchange['user']}\n"
            formatted += f"🤖 **AI:** {exchange['assistant']}\n"
            formatted += "---\n"
        return formatted
    
    def clear(self):
        """Clear conversation history"""
        self.history = []
    
    def export(self) -> Tuple[str, str]:
        """Export history to JSON file"""
        if not self.history:
            return "❌ No history to export!", ""
        
        try:
            filename = f"{Config.HISTORY_DIR}/conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(self.history, f, indent=2, ensure_ascii=False)
            return f"✅ Exported to {filename}", self.format_history()
        except Exception as e:
            return f"❌ Export Error: {str(e)}", self.format_history()

# UI STYLING
class UIStyles:
    """UI styling constants"""
    
    CUSTOM_CSS = """
    .gradio-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        min-height: 100vh !important;
    }
    
    .gr-panel {
        background: white !important;
        border-radius: 16px;
        border: none !important;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.15);
    }
    
    .gr-textbox {
        border-radius: 10px !important;
        border: 2px solid #e0e0e0 !important;
        font-size: 14px !important;
        background: #f8f9fa !important;
        transition: all 0.3s ease;
    }
    
    .gr-textbox:focus {
        border-color: #667eea !important;
        background: white !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    .gr-button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 15px !important;
        padding: 10px 24px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .gr-button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }
    
    .gr-button:active {
        transform: translateY(0);
    }
    
    .gr-slider {
        border-radius: 10px !important;
    }
    
    .gr-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 32px !important;
        font-weight: 800 !important;
        margin-bottom: 8px !important;
    }
    
    .gr-description {
        color: #666 !important;
        font-size: 15px !important;
        margin-bottom: 24px !important;
    }
    
    .gr-label {
        font-weight: 600 !important;
        color: #333 !important;
        font-size: 13px !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    """

# MAIN APPLICATION
class FlanT5App:
    """Main application class"""
    
    def __init__(self):
        """Initialize application"""
        self.model_manager = ModelManager(Config.MODEL_NAME)
        self.history_manager = HistoryManager(Config.MAX_HISTORY_ITEMS)
    
    def generate_response(self, prompt: str, temperature: float, top_p: float, max_tokens: int) -> Tuple[str, str]:
        """Generate AI response and update history"""
        if not prompt.strip():
            return "⚠️ Please enter a prompt.", self.history_manager.format_history()
        
        response = self.model_manager.generate(prompt, temperature, top_p, max_tokens)
        self.history_manager.add_exchange(prompt, response)
        return response, self.history_manager.format_history()
    
    def clear_history(self) -> Tuple[str, str]:
        """Clear conversation history"""
        self.history_manager.clear()
        return "✅ Conversation history cleared!", "📭 History cleared. Ready for new conversation!"
    
    def export_history(self) -> Tuple[str, str]:
        """Export conversation history"""
        msg, history = self.history_manager.export()
        return msg, history
    
    def build_ui(self) -> gr.Blocks:
        """Build Gradio UI"""
        with gr.Blocks(
            theme=gr.themes.Soft(
                primary_hue=Config.THEME_PRIMARY,
                secondary_hue=Config.THEME_SECONDARY
            ),
            css=UIStyles.CUSTOM_CSS
        ) as demo:
            gr.Markdown("# 🤖 Flan-T5 AI Assistant")
            gr.Markdown("Advanced conversational AI with customizable parameters and conversation tracking")
            
            with gr.Row():
                with gr.Column(scale=2):
                    # Input section
                    prompt_input = gr.Textbox(
                        lines=5,
                        placeholder="Ask me anything... I'm here to help! 🤖",
                        label="Your Input"
                    )
                    
                    # Parameters
                    with gr.Row():
                        temperature_slider = gr.Slider(
                            minimum=0.1,
                            maximum=2.0,
                            value=Config.TEMPERATURE_DEFAULT,
                            step=0.1,
                            label="Temperature (Creativity)",
                            info="Lower = focused, Higher = creative"
                        )
                        top_p_slider = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=Config.TOP_P_DEFAULT,
                            step=0.05,
                            label="Top P (Diversity)",
                            info="Controls response diversity"
                        )
                        max_tokens_slider = gr.Slider(
                            minimum=50,
                            maximum=Config.MAX_TOKENS_LIMIT,
                            value=Config.MAX_TOKENS_DEFAULT,
                            step=10,
                            label="Max Tokens",
                            info="Response length"
                        )
                    
                    with gr.Row():
                        submit_btn = gr.Button("🚀 Generate Response", scale=2)
                        clear_btn = gr.Button("🗑️ Clear History")
                        export_btn = gr.Button("💾 Export")
                    
                    # Output sections
                    response_output = gr.Textbox(
                        label="AI Response",
                        lines=8,
                        interactive=False
                    )
                    
                    status_msg = gr.Textbox(
                        label="Status",
                        interactive=False,
                        value="✨ Ready to chat!"
                    )
                
                with gr.Column(scale=1):
                    history_display = gr.Markdown(
                        value="📭 No conversation yet. Start by entering a prompt!",
                        label="📝 Conversation History"
                    )
            
            submit_btn.click(
                fn=self.generate_response,
                inputs=[prompt_input, temperature_slider, top_p_slider, max_tokens_slider],
                outputs=[response_output, history_display]
            )
            
            clear_btn.click(
                fn=self.clear_history,
                outputs=[status_msg, history_display]
            )
            
            export_btn.click(
                fn=self.export_history,
                outputs=[status_msg, history_display]
            )
            
            return demo

# ENTRY POINT
def main():
    """Main entry point"""
    print("\n🚀 Starting Flan-T5 AI Assistant...\n")
    
    app = FlanT5App()
    demo = app.build_ui()
    
    print("✅ Application ready!")
    print("📱 Opening browser interface...\n")
    
    demo.launch(share=True, inbrowser=True)

if __name__ == "__main__":
    main()