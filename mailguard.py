
import os
import re
import math
import random
from collections import Counter
from email import policy
from email.parser import BytesParser


# 1. Extract text from email files

def read_email(filepath):
    try:
        with open(filepath, "rb") as file:
            msg = BytesParser(policy=policy.default).parse(file)

        subject = str(msg.get("subject", ""))

        body = ""

        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    try:
                        body += part.get_content()
                    except Exception:
                        pass
        else:
            try:
                body = msg.get_content()
            except Exception:
                body = ""

        return subject + " " + body

    except Exception:
        return ""


# 2. Preprocess email text

def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


# 3. Load email dataset

def load_emails(folder, label):
    emails = []

    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")]

        for filename in files:
            if filename.startswith(".") or filename.upper() == "README":
                continue

            path = os.path.join(root, filename)

            message = read_email(path)

            if message.strip():
                emails.append((label, message))

    return emails


# 4. Naive Bayes Classifier

class MailGuard:

    def __init__(self):
        self.word_counts = {
            "spam": Counter(),
            "ham": Counter()
        }

        self.class_counts = Counter()
        self.vocabulary = set()
        self.total_words = Counter()

    def train(self, data):

        for label, message in data:

            words = tokenize(message)

            self.class_counts[label] += 1
            self.word_counts[label].update(words)
            self.vocabulary.update(words)

        for label in ["spam", "ham"]:
            self.total_words[label] = sum(
                self.word_counts[label].values()
            )

    def predict(self, message):

        words = tokenize(message)

        total = sum(self.class_counts.values())
        vocab_size = len(self.vocabulary)

        scores = {}

        for label in ["spam", "ham"]:

            prior = self.class_counts[label] / total
            score = math.log(prior)

            for word in words:

                count = self.word_counts[label][word]

                likelihood = (
                    (count + 1) /
                    (self.total_words[label] + vocab_size)
                )

                score += math.log(likelihood)

            scores[label] = score

        prediction = max(scores, key=scores.get)

        max_score = max(scores.values())

        probs = {
            label: math.exp(score - max_score)
            for label, score in scores.items()
        }

        denominator = sum(probs.values())

        probs = {
            label: value / denominator
            for label, value in probs.items()
        }

        return prediction, probs


# 5. Split data into training and testing sets

def split_data(data):

    random.seed(42)

    spam = [x for x in data if x[0] == "spam"]
    ham = [x for x in data if x[0] == "ham"]

    random.shuffle(spam)
    random.shuffle(ham)

    spam_point = int(len(spam) * 0.8)
    ham_point = int(len(ham) * 0.8)

    training = spam[:spam_point] + ham[:ham_point]
    testing = spam[spam_point:] + ham[ham_point:]

    random.shuffle(training)
    random.shuffle(testing)

    return training, testing


# 6. Evaluate classifier

def evaluate(model, testing):

    matrix = {
        "spam": {"spam": 0, "ham": 0},
        "ham": {"spam": 0, "ham": 0}
    }

    correct = 0

    for actual, message in testing:

        predicted, _ = model.predict(message)

        matrix[actual][predicted] += 1

        if actual == predicted:
            correct += 1

    accuracy = correct / len(testing) * 100

    print("\n========== EVALUATION ==========")
    print("Testing emails:", len(testing))
    print("Correct predictions:", correct)
    print(f"Accuracy: {accuracy:.2f}%")

    print("\nConfusion Matrix")
    print("                 Predicted")
    print("                 Spam    Ham")

    print(
        "Actual Spam     ",
        matrix["spam"]["spam"],
        "      ",
        matrix["spam"]["ham"]
    )

    print(
        "Actual Ham      ",
        matrix["ham"]["spam"],
        "      ",
        matrix["ham"]["ham"]
    )


# 7. Interactive email checker

def email_checker(model):

    print("\n========== MAILGUARD AI ==========")
    print("Enter an email to check.")
    print("Type exit to close.")

    while True:

        message = input("\nEnter email: ")

        if message.lower().strip() == "exit":
            print("MailGuard closed.")
            break

        if not message.strip():
            print("Please enter a message.")
            continue

        result, probabilities = model.predict(message)

        print("\n---------- RESULT ----------")

        if result == "spam":
            print("Email Status: SPAM")
        else:
            print("Email Status: NOT SPAM")

        print(
            f"Spam Probability: "
            f"{probabilities['spam'] * 100:.2f}%"
        )

        print(
            f"Ham Probability: "
            f"{probabilities['ham'] * 100:.2f}%"
        )


# 8. Main function

def main():

    base = os.path.dirname(os.path.abspath(__file__))

    ham_folder = os.path.join(base, "easy_ham")
    spam_folder = os.path.join(base, "spam_2")

    print("Loading email dataset...")

    if not os.path.isdir(ham_folder) or not os.path.isdir(spam_folder):
        print("Dataset folders not found!")
        print("Please check easy_ham and spam_2 folders.")
        return

    ham_emails = load_emails(ham_folder, "ham")
    spam_emails = load_emails(spam_folder, "spam")

    data = ham_emails + spam_emails

    print("Normal emails:", len(ham_emails))
    print("Spam emails:", len(spam_emails))
    print("Total emails:", len(data))

    if not ham_emails or not spam_emails:
        print("Both categories must contain email files.")
        return

    training, testing = split_data(data)

    print("Training emails:", len(training))
    print("Testing emails:", len(testing))

    model = MailGuard()

    print("\nTraining MailGuard AI...")
    model.train(training)

    print("Training completed!")

    evaluate(model, testing)

    email_checker(model)


if __name__ == "__main__":
    main()
