\# Amazon Alexa Review Sentiment Analysis



A web app that predicts whether an Amazon Alexa review is positive or negative.



\*\*Live app:\*\* https://alexa-sentiment-analysis-rv4xqpmcyniftmpgngsrtp.streamlit.app/



\## How it works

\- Model: Bag-of-words + Logistic Regression (scikit-learn pipeline)

\- Interface: Streamlit

\- Type a review, click Predict, and get a sentiment with a confidence score



\## Run locally

pip install -r requirements.txt

streamlit run app.py



\## Known limitation

Negation such as "not bad" can be misclassified.

