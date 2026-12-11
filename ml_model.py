"""A small, real scikit-learn text classifier for transaction categories."""

from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


TRAINING_EXAMPLES = {
    "Salary": [
        "monthly salary payroll from employer",
        "salary credit from company",
        "monthly wages deposited",
        "paycheck salary payment",
    ],
    "Freelance": [
        "freelance web design client payment",
        "consulting project invoice paid",
        "graphic design contract income",
        "side project payment received",
    ],
    "Investment": [
        "mutual fund dividend payout",
        "stock investment returns credited",
        "fixed deposit interest income",
        "investment dividend received",
    ],
    "Gift": [
        "birthday gift money received",
        "cash gift from family",
        "festival money from relatives",
        "gift received from friend",
    ],
    "Rent": [
        "monthly apartment house rent",
        "paid rent to landlord",
        "home rental payment",
        "monthly flat rent transfer",
    ],
    "Groceries": [
        "vegetables fruit and grocery shopping",
        "supermarket household groceries",
        "milk bread and grocery store",
        "monthly food and kitchen supplies",
    ],
    "Transport": [
        "metro card recharge and bus pass",
        "uber cab taxi ride fare",
        "petrol fuel for scooter",
        "auto rickshaw travel payment",
    ],
    "Dining": [
        "restaurant dinner with friends",
        "food delivery lunch order",
        "cafe coffee and snacks",
        "takeaway meal restaurant bill",
    ],
    "Utilities": [
        "electricity water and gas bill",
        "monthly internet broadband bill",
        "phone mobile recharge bill",
        "utility bill payment",
    ],
    "Healthcare": [
        "doctor appointment consultation fee",
        "pharmacy prescription medicines",
        "hospital medical checkup bill",
        "health insurance premium payment",
    ],
    "Shopping": [
        "clothes shoes online shopping",
        "new headphones electronics purchase",
        "household items store purchase",
        "festival gifts and clothing",
    ],
    "Entertainment": [
        "movie cinema tickets",
        "concert show event tickets",
        "weekend amusement park visit",
        "gaming entertainment purchase",
    ],
    "Education": [
        "online course tuition class fee",
        "college books and study material",
        "training workshop enrollment fee",
        "school education fees",
    ],
    "Travel": [
        "train tickets holiday trip booking",
        "flight hotel vacation reservation",
        "bus ticket travel out of town",
        "weekend trip accommodation",
    ],
    "Subscriptions": [
        "monthly streaming subscription renewal",
        "netflix music app membership",
        "software monthly subscription plan",
        "recurring online service membership",
    ],
    "Other Income": [
        "cashback reward credited to account",
        "refund received from online store",
        "miscellaneous income payment",
        "reimbursement received from employer",
    ],
    "Other Expense": [
        "miscellaneous one time expense",
        "cash payment for other items",
        "general personal expense",
        "unclassified purchase payment",
    ],
}


@lru_cache(maxsize=1)
def get_model() -> Pipeline:
    """Train and cache the classifier from the small labeled examples above."""
    texts = [
        example
        for category_examples in TRAINING_EXAMPLES.values()
        for example in category_examples
    ]
    labels = [
        category
        for category, category_examples in TRAINING_EXAMPLES.items()
        for _ in category_examples
    ]
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )
    return model.fit(texts, labels)


def predict_category(description: str) -> dict[str, str | float]:
    """Predict a category, confidence, and the strongest supporting words."""
    cleaned_description = description.strip()
    if not cleaned_description:
        raise ValueError("Enter a description before requesting a prediction.")

    model = get_model()
    probabilities = model.predict_proba([cleaned_description])[0]
    best_index = int(probabilities.argmax())
    category = str(model.classes_[best_index])
    confidence = float(probabilities[best_index])

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    description_vector = vectorizer.transform([cleaned_description])
    class_index = list(classifier.classes_).index(category)
    contributions = description_vector.multiply(
        classifier.coef_[class_index]
    ).toarray()[0]
    feature_names = vectorizer.get_feature_names_out()
    strongest_terms = [
        str(feature_names[index])
        for index in contributions.argsort()[::-1]
        if contributions[index] > 0
    ][:3]

    if strongest_terms:
        explanation = (
            "The model matched description terms: "
            + ", ".join(f'"{term}"' for term in strongest_terms)
            + "."
        )
    else:
        explanation = (
            "The description had no strong known keyword match; the model "
            "selected the closest category from its training examples."
        )
    return {
        "category": category,
        "confidence": confidence,
        "explanation": explanation,
    }
