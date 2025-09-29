from sentence_transformers import SentenceTransformer
import os

model_name = "BAAI/bge-large-en-v1.5"
save_path = "./local_bge_model"  # Nereye kaydedilecekse

model = SentenceTransformer(model_name)
model.save(save_path)
path = os.getcwd()
file_folder = os.path.join(path, save_path)
print(f'{file_folder} saved.')
