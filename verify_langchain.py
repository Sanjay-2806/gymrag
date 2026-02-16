import langchain
import langchain.chains
print(dir(langchain.chains))
try:
    from langchain.chains import RetrievalQA
    print("RetrievalQA found in langchain.chains")
except ImportError:
    print("RetrievalQA NOT found in langchain.chains")
