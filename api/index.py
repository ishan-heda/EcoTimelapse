import os
import json
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from groq import Groq

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Map variables from environmental configurations
load_dotenv(dotenv_path=os.path.join(BASE_DIR, '.env'))

# Instantiating Flask with explicit root-relative paths to block TemplateNotFound asset losses
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, 'templates'))
application = app

# Establish clean Groq validation initialization layers
groq_api_key = os.environ.get("GROQ_API_KEY")
client = Groq(api_key=groq_api_key) if groq_api_key else None

@app.route('/')
def home():
    """Serves the modernized global context-aware interface dashboard terminal."""
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def handle_chat():
    """Chatbot Endpoint: Handles general interactive conversation with users regarding planetary threat indices."""
    if not client:
        return jsonify({"output": "Configuration Error: GROQ_API_KEY could not be validated by server runtime."}), 500

    data = request.get_json() or {}
    message = data.get('message', '')
    context = data.get('context', {}) or {}

    system_prompt = (
        "You are the EcoTimelapse AI Interactive Copilot. You assist users in understanding "
        "planetary climate risk simulations, geographical anomalies, weather receptor metrics, "
        "and environmental trends. Keep answers highly informative, precise, and under 4 concise sentences."
    )

    # Inject the user's currently active simulation parameters so the assistant can answer
    # questions about what they're actively looking at on the dashboard.
    if any(context.get(k) for k in ('location', 'feature', 'year', 'pathway')):
        system_prompt += (
            "\n\nThe user currently has the following simulation parameters active on their dashboard: "
            f"Location: {context.get('location', 'N/A')}, "
            f"Feature: {context.get('feature', 'N/A')}, "
            f"Target Year: {context.get('year', 'N/A')}, "
            f"Policy Pathway: {context.get('pathway', 'N/A')}. "
            "If the user's question relates to their current view, ground your answer in these active parameters."
        )

    try:
        completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message}
            ],
            model="llama-3.3-70b-versatile"
        )
        ai_response = completion.choices[0].message.content
        return jsonify({"output": ai_response})
    except Exception as e:
        return jsonify({"output": f"Chatbot execution exception during processing: {str(e)}"}), 500

@app.route('/api/timelapse', methods=['POST'])
def handle_timelapse():
    """Mode 1 Endpoint: Evaluates context compatibility, corrects mismatch flags, and yields AI forecasts."""
    if not client:
        return jsonify({"output": "Configuration Error: GROQ_API_KEY could not be validated by server runtime."}), 500

    data = request.get_json() or {}
    location = data.get('location', 'Global Core')
    feature = data.get('feature', 'glaciers')
    target_year = data.get('year', '2040')
    pathway = data.get('pathway', 'business_as_usual')

    # Step A: Query Llama-3.3 to execute a validation assessment on the chosen parameters
    validation_system_prompt = (
        "You are a strict biophysical geography validation matrix. "
        "Your task is to analyze if a requested environmental indicator feature makes physical, biological, "
        "and geographical sense for a given location. Respond strictly in valid JSON format matching this schema:\n"
        "{\n"
        "  \"context_mismatch\": true or false,\n"
        "  \"mismatch_message\": \"Explanation statement if mismatch is true, otherwise empty string.\",\n"
        "  \"resolved_feature\": \"The selected feature string, OR if mismatch is true, select the most scientifically relevant alternative out of: ['glaciers', 'forests', 'ocean_levels', 'wildfires', 'desertification']\"\n"
        "}"
    )
    
    validation_user_prompt = f"Evaluate target location context: '{location}' against requested simulation parameter: '{feature}'."

    context_mismatch = False
    mismatch_message = ""
    resolved_feature = feature

    try:
        val_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": validation_system_prompt},
                {"role": "user", "content": validation_user_prompt}
            ],
            model="llama-3.3-70b-versatile",
            response_format={"type": "json_object"}
        )
        parsed_val = json.loads(val_completion.choices[0].message.content)
        context_mismatch = parsed_val.get("context_mismatch", False)
        mismatch_message = parsed_val.get("mismatch_message", "")
        resolved_feature = parsed_val.get("resolved_feature", feature)
    except Exception as ex:
        # Graceful fallback logic loops in case JSON processing drops out
        resolved_feature = feature

    # Real-world trend direction for each indicator, used to anchor the AI narrative so it
    # doesn't describe glaciers/forests as growing or ocean/wildfire/desertification as shrinking.
    FEATURE_DIRECTION = {
        "glaciers": "declining — shrinking ice coverage and mass over time",
        "forests": "declining — shrinking canopy and vegetation cover over time",
        "ocean_levels": "rising — expanding sea levels and coastal encroachment over time",
        "wildfires": "increasing — growing frequency, intensity, and burn extent over time",
        "desertification": "expanding — growing arid land extent over time",
    }
    direction_note = FEATURE_DIRECTION.get(resolved_feature, "changing over time")

    # Step B: Generate the long range climate timeline analysis using our verified/adapted feature set
    system_prompt = (
        "You are an advanced planetary ecosystem simulation engine tracking climate risks globally. "
        "Formulate clear, analytical climate forecast metrics based on the active policy scenario. "
        "Keep your output highly precise, professional, and limited to 3 concise sentences."
    )
    
    user_prompt = (
        f"Generate a long-range tracking summary report for the geographic region: '{location}'. "
        f"Provide analytical data projections tracking the active parameter feature: {resolved_feature.upper()} by the year {target_year} "
        f"under the environmental policy pathway model context: {pathway.replace('_', ' ').upper()}. "
        f"Note: under most policy pathways, {resolved_feature.upper()} is naturally {direction_note}. "
        f"An aggressive mitigation pathway should slow this trend, not reverse its direction. Reflect this directionality accurately."
    )

    try:
        completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            model="llama-3.3-70b-versatile"
        )
        ai_response = completion.choices[0].message.content
        
        return jsonify({
            "context_mismatch": context_mismatch,
            "mismatch_message": mismatch_message,
            "resolved_feature": resolved_feature,
            "output": ai_response
        })
    except Exception as e:
        return jsonify({"output": f"Groq Infrastructure Interruption encountered during runtime simulation loops: {str(e)}"}), 500

@app.route('/api/advisor', methods=['POST'])
def handle_advisor():
    """Mode 2 Endpoint: Discharges actionable global environmental mitigation roadmaps."""
    if not client:
        return jsonify({"output": "Configuration Error: GROQ_API_KEY could not be validated by server runtime."}), 500

    data = request.get_json() or {}
    crisis = data.get('crisis', 'deforestation')

    system_prompt = (
        "You are a master planetary green strategy director and ecosystem infrastructure mitigation architect. "
        "Formulate precise international development metrics in exactly 3 bullet points or fewer."
    )
    user_prompt = f"Provide clear structural target goals, regional carbon emission milestones, and adaptation plans for {crisis}."

    try:
        completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            model="llama-3.3-70b-versatile"
        )
        ai_response = completion.choices[0].message.content
        return jsonify({"output": ai_response})
    except Exception as e:
        return jsonify({"output": f"Groq Pipeline Interruption encountered during advisor processing: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True)