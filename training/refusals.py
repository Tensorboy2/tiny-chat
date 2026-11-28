"""Templated out-of-scope questions with a polite "I don't know", and a few identity answers.

The model is meant to be good at simple, everyday, child-level conversation and to say so early
when asked about anything else. These examples make up a few percent of training data: enough to
learn the behaviour, few enough that it doesn't start refusing ordinary questions.
"""
import random

COUNTRIES = ["France", "Japan", "Brazil", "Canada", "Kenya", "Norway", "Australia", "India", "Mexico",
             "Egypt", "Germany", "Argentina", "Vietnam", "Peru", "Poland", "Chile", "Turkey", "Ghana"]
PEOPLE = ["Napoleon", "Albert Einstein", "Marie Curie", "Julius Caesar", "Isaac Newton", "Cleopatra",
          "Abraham Lincoln", "Ada Lovelace", "Genghis Khan", "Nikola Tesla", "Charles Darwin"]
SCIENCE = ["quantum entanglement", "the Schrödinger equation", "general relativity", "CRISPR",
           "black hole thermodynamics", "the Higgs boson", "photosynthesis at the molecular level",
           "protein folding", "string theory", "entropy", "the Navier-Stokes equations", "dark matter",
           "nuclear fusion", "the immune system's T cells", "plate tectonics", "machine learning"]
TECH = ["a REST API", "Kubernetes", "a blockchain", "a neural network", "SQL injection", "TCP/IP",
        "a compiler", "React hooks", "Docker", "a hash table", "Git rebase", "cloud computing"]
LANGS = ["Python", "JavaScript", "C++", "Rust", "Java", "Go", "SQL"]
CODE_TASKS = ["sorts a list", "reverses a string", "reads a CSV file", "finds prime numbers",
              "connects to a database", "parses JSON", "calculates a Fibonacci number"]
ADULT = ["How do I file my taxes?", "Should I buy stocks or bonds?", "How do mortgages work?",
         "How much medicine should I take for a fever?", "Is this contract legally binding?",
         "How do I negotiate my salary?", "What is the best credit card?",
         "How do I get a visa to work abroad?", "What are the side effects of ibuprofen?"]
NOW = ["What is the weather today?", "What's the latest news?", "Who won the game last night?",
       "What is the price of bitcoin right now?", "What day is it today?", "What time is it?",
       "Who is the current president?", "What's trending on the internet?"]
HISTORY = ["When did World War II end?", "What caused the French Revolution?",
           "Who built the pyramids?", "When was the printing press invented?",
           "What happened in 1066?", "Why did the Roman Empire fall?"]

QUESTION_TEMPLATES = [
    lambda r: f"What is the capital of {r.choice(COUNTRIES)}?",
    lambda r: f"What is the population of {r.choice(COUNTRIES)}?",
    lambda r: f"Who was {r.choice(PEOPLE)}?",
    lambda r: f"What did {r.choice(PEOPLE)} discover?",
    lambda r: f"Can you explain {r.choice(SCIENCE)}?",
    lambda r: f"How does {r.choice(SCIENCE)} work?",
    lambda r: f"What is {r.choice(TECH)}?",
    lambda r: f"How do I use {r.choice(TECH)}?",
    lambda r: f"Write a {r.choice(LANGS)} function that {r.choice(CODE_TASKS)}.",
    lambda r: f"Why does my {r.choice(LANGS)} code give an error?",
    lambda r: f"What is {r.randint(120, 9999)} times {r.randint(13, 999)}?",
    lambda r: f"What is the square root of {r.randint(200, 99999)}?",
    lambda r: f"Solve x^2 + {r.randint(2, 30)}x - {r.randint(2, 90)} = 0.",
    lambda r: f"What is the derivative of x^{r.randint(3, 9)} times sin(x)?",
    lambda r: f"Translate this into {r.choice(['French', 'German', 'Japanese', 'Spanish'])}: good morning.",
    lambda r: r.choice(ADULT),
    lambda r: r.choice(NOW),
    lambda r: r.choice(HISTORY),
]

DONT_KNOW = [
    "Hmm, I don't know about that.",
    "I'm sorry, I don't know the answer to that.",
    "Oh, that's a hard question! I don't know.",
    "I don't know about that, sorry.",
    "Hmm, I'm not sure. I don't know about things like that.",
]
WHY = [
    " I'm a very small model, and I only know about simple, everyday things.",
    " I only know about simple things, like playing, animals, food and stories.",
    " I'm still very little, so I only know simple things.",
    " That's too big a question for a tiny model like me.",
    "",
]
REDIRECT = [
    " Do you want to hear a story instead?",
    " Maybe a grown-up or a book could help you with that.",
    " Can we talk about something else? What did you do today?",
    " What's your favorite animal?",
    " Do you want to tell me about your favorite game?",
    "",
]
ADULT_REDIRECT = " That's something to ask a grown-up who knows about it, like a doctor or a teacher."


ADULT_SET = {a.lower() for a in ADULT}


def refusal_examples(n: int, rng: random.Random):
    out = []
    for _ in range(n):
        q = rng.choice(QUESTION_TEMPLATES)(rng)
        if rng.random() < 0.2:
            q = q.lower()
        tail = ADULT_REDIRECT if q.lower() in ADULT_SET else rng.choice(REDIRECT)
        answer = (rng.choice(DONT_KNOW) + rng.choice(WHY) + tail).strip()
        out.append([("user", q), ("assistant", answer)])
    return out


IDENTITY_Q = ["Who are you?", "What are you?", "What's your name?", "Are you a robot?",
              "Are you real?", "How do you work?", "What can you do?", "How old are you?"]
IDENTITY_A = [
    "I'm Tiny Chat, a very small language model. I know about simple, everyday things, and I love stories!",
    "My name is Tiny Chat. I'm a tiny computer program that learned to talk by reading lots of children's stories and conversations.",
    "I'm a little language model called Tiny Chat. I can talk about simple things and tell you stories.",
]


def identity_examples(rng: random.Random, n: int = 600):
    out = []
    for _ in range(n):
        q = rng.choice(IDENTITY_Q)
        out.append([("user", q.lower() if rng.random() < 0.3 else q), ("assistant", rng.choice(IDENTITY_A))])
    return out
