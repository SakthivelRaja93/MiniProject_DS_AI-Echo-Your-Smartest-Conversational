# Mini Project 4: DS_AI Echo - Your Smartest Conversational Partner


##Prepare labeled example utterances

```json
{
  "intents": [
    {"tag": "greeting", "patterns": ["hello", "hi there", "good morning", "hey assistant"], "responses": ["Hello! What can I help you with?"]},
    {"tag": "course_help", "patterns": ["help me choose a course", "what can I learn", "show me course options", "I need help finding a course"], "responses": ["Tell me the subject or skill you want to learn."]},
    {"tag": "project_help", "patterns": ["how do I start my project", "help me debug my project", "what should my README include", "I need project guidance"], "responses": ["Start by checking the requirements, then build and test one feature at a time."]},
    {"tag": "progress", "patterns": ["how can I track my progress", "where are my completed lessons", "show my learning progress", "how do I see my progress"], "responses": ["I cannot access your account progress. Check your learning dashboard for the current status."]},
    {"tag": "thanks", "patterns": ["thanks", "thank you", "that helped", "thanks for your help"], "responses": ["You're welcome. What else can I help with?"]}
  ]
}
```
##Train and save an NLP classifier

Create `train_model.py`:

```python
import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


with open("intents.json", encoding="utf-8") as file:
    intent_data = json.load(file)["intents"]

texts = []
labels = []
for intent in intent_data:
    for phrase in intent["patterns"]:
        texts.append(phrase)
        labels.append(intent["tag"])

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.25, random_state=42, stratify=labels
)
model = Pipeline(
    steps=[
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, strip_accents="unicode")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]
)
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test), zero_division=0))
joblib.dump(model, "intent_model.joblib")
print("Saved intent_model.joblib")
```

Run:

```powershell
.\.venv\Scripts\python.exe train_model.py
```

The included phrases are too few to support meaningful accuracy claims. Record per-intent precision/recall/F1 on examples the model did not train on; collect user feedback and improve the dataset.

##Build the conversational interface

Create `app.py`:

```python
import json
import random

import joblib
import streamlit as st


st.set_page_config(page_title="AI Echo", layout="centered")
st.title("AI Echo")
st.caption("A small NLP intent demo. It does not access your GUVI account or personal data.")

model = joblib.load("intent_model.joblib")
with open("intents.json", encoding="utf-8") as file:
    intents = {item["tag"]: item for item in json.load(file)["intents"]}

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me about courses, project help, or learning progress."}
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Type a message")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    probabilities = model.predict_proba([prompt])[0]
    best_index = probabilities.argmax()
    confidence = float(probabilities[best_index])
    tag = model.classes_[best_index]
    if confidence < 0.45:
        answer = "I am not sure I understood. Could you rephrase or ask about a supported topic?"
    else:
        answer = random.choice(intents[tag]["responses"])

    with st.chat_message("assistant"):
        st.markdown(answer)
        st.caption(f"Detected intent: {tag} | confidence: {confidence:.2f}")
    st.session_state.messages.append({"role": "assistant", "content": answer})
```