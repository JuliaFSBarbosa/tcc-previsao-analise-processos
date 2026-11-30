from sklearn.naive_bayes import BernoulliNB

from comum import avaliar

modelo = BernoulliNB()

avaliar('Naive Bayes', modelo, 'naive_bayes')
