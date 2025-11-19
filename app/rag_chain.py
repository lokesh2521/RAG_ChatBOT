
import os
from dotenv import load_dotenv
load_dotenv()

from groq import Groq
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate

DB_DIR = "chroma_db"

system_template = """
Answer ONLY using the context below.
If the answer is not in the context, say 'I don't know'.
Context:
{context}
"""

prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", system_template),
        ("human", "Question: {question}")
    ]
)

class RAGService:
    def __init__(self):
        # Embeddings from MiniLM
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # Load my vector DB
        self.db = Chroma(
            persist_directory=DB_DIR,
            embedding_function=self.embeddings
        )

        # here i am my caling Groq API 
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    def answer(self, question, k: int = 4):
        docs = self.db.similarity_search(question, k=k)
        context = "\n\n".join(d.page_content for d in docs)

        prompt = prompt_template.format(context=context, question=question)

        response = self.client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}]
        )

        return response.choices[0].message.content
    