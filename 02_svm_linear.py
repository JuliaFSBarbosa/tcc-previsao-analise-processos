from sklearn.svm import LinearSVC

from comum import SEMENTE, avaliar

modelo = LinearSVC(max_iter=10000, random_state=SEMENTE)

avaliar('SVM Linear', modelo, 'svm_linear')
