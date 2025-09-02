import os
from PyPDF2 import PdfReader
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.vectorstores import Chroma
from langchain.chat_models import ChatGoogleGenerativeAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

# -------------------------------
# 1️⃣ Load PDFs from a local folder
# -------------------------------
pdf_folder = "pdfs"  # create a folder named 'pdfs' in your project
docs = []

for file_name in os.listdir(pdf_folder):
    if file_name.endswith(".pdf"):
        file_path = os.path.join(pdf_folder, file_name)
        pdf_reader = PdfReader(file_path)
        text = "\n".join(filter(None, [page.extract_text() for page in pdf_reader.pages]))
        if text:
            docs.append(Document(page_content=text, metadata={"source": file_name}))

print(f"[INFO] Loaded {len(docs)} PDFs.")

# -------------------------------
# 2️⃣ Split documents into chunks
# -------------------------------
text_splitter = RecursiveCharacterTextSplitter(chunk_size=256, chunk_overlap=50)
chunks = text_splitter.split_documents(docs)
print(f"[INFO] Split into {len(chunks)} chunks.")

# -------------------------------
# 3️⃣ Create embeddings and vector store
# -------------------------------
embeddings = HuggingFaceInstructEmbeddings(
    model_name="hkunlp/instructor-base", model_kwargs={"device": "cpu"}
)
vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})
print("[INFO] Vector store ready.")

# -------------------------------
# 4️⃣ Initialize LLM
# -------------------------------
model = ChatGoogleGenerativeAI(model="gemini-1.5", temperature=0, max_output_tokens=512)

# -------------------------------
# 5️⃣ Chat loop
# -------------------------------
print("\n[INFO] StudyMate is ready! Type your question (or 'exit' to quit).")

while True:
    user_input = input("\nYou: ")
    if user_input.lower() in ["exit", "quit"]:
        print("[I]()")

