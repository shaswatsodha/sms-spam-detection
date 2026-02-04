import joblib
import os

# Load model & vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Spam keywords (rule-based)
SPAM_KEYWORDS = [
    "lottery", "bonus", "prize", "won", "winner",
    "claim", "award", "free", "cash", "reward"
]

BLOCKLIST_FILE = "blocked_senders.txt"

# Load blocked senders
if os.path.exists(BLOCKLIST_FILE):
    with open(BLOCKLIST_FILE, "r") as f:
        blocked_senders = set(line.strip() for line in f)
else:
    blocked_senders = set()

print("📨 Spam Detection System with AUTO-BLOCK")
print("Type 'exit' to quit\n")

while True:
    sender = input("Sender number/email: ").strip()
    if sender.lower() == "exit":
        break

    message = input("Message: ").strip()
    if message.lower() == "exit":
        break

    # 🚫 Already blocked
    if sender in blocked_senders:
        print("🚫 BLOCKED (sender already in blocklist)")
        continue

    msg_lower = message.lower()

    # 🔥 KEYWORD-BASED BLOCK
    if any(word in msg_lower for word in SPAM_KEYWORDS):
        print("🚨 SPAM DETECTED (keyword)")
        blocked_senders.add(sender)
        with open(BLOCKLIST_FILE, "a") as f:
            f.write(sender + "\n")
        print("🚫 Sender auto-blocked")
        continue

    # 🤖 ML-based detection
    msg_vec = vectorizer.transform([message])
    spam_prob = model.predict_proba(msg_vec)[0][1]

    if spam_prob >= 0.35:
        print(f"🚨 SPAM DETECTED (ML) | Probability: {spam_prob:.2f}")
        blocked_senders.add(sender)
        with open(BLOCKLIST_FILE, "a") as f:
            f.write(sender + "\n")
        print("🚫 Sender auto-blocked")
    else:
        print(f"✅ NORMAL MESSAGE | Probability: {spam_prob:.2f}")
