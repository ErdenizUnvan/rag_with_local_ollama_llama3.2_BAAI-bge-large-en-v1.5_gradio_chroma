#pip install chromadb
#pip install langchain_huggingface
#pip install langchain_community
#pip install langchain
#pip install llama_index
#pip install llama-index-llms-ollama
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from llama_index.llms.ollama import Ollama
from llama_index.core import Settings
import os

#print('llama modeli hazirla')
# Ollama modeli ayarı
LLAMA_MODEL_URL = "http://127.0.0.1:11434"
MODEL_NAME = "llama3.2"
Settings.llm = Ollama(model=MODEL_NAME,
 base_url=LLAMA_MODEL_URL,request_timeout=120.0)

#print('pdf icerigini hazirla')
# 1. PDF Yükleme ve Metin Parçalama
documents = PyPDFLoader("nestle.pdf").load()
chunks = CharacterTextSplitter(chunk_size=256, chunk_overlap=50).split_documents(documents)

#print('embedding islemi basladi')
# 2. Embedding ve Vektör DB
model_path = "./local_bge_model"
path = os.getcwd()
model_folder = os.path.join(path, model_path)
embeddings = HuggingFaceEmbeddings(model_name=model_folder)
vector_db = Chroma.from_documents(chunks, embeddings)
#print('embedding islemi bitti')

# 3. Soru sor ve benzer içerikleri getir
while True:
    query = input("Soru: ")
    query=query.lower()
    if not query or query.isspace():
        print('write sth')
    elif query in ['quit','bye','exit']:
        break
    else:
        relevant_docs = vector_db.similarity_search(query, k=3)
        context = "\n\n".join(doc.page_content for doc in relevant_docs)
        #print('soruyla ilgili kisimlar bulundu')
        #print(f'context: {context}\n\n')
        # 4. Prompt hazırla ve LLaMA3'e gönder ve yanıtı göster
        llama_model = Settings.llm
        my_prompt = f"Answer the question based on the context below, if the question is not related with the context below then only answer by saying that it is not related :\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"
        #print(f'my_prompt: {my_prompt}\n\n')
        #print('llama"ya gonder.')
        try:
            #print("sending to llama:")
            response = llama_model.complete(prompt=my_prompt)
            print(response)

        except Exception as e:
            print("Exception: ", e)
            break
