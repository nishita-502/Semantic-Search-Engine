**PDF Semantic Search with LangChain**

Simple project that loads a PDF, splits text, creates embeddings with Hugging Face, stores them in a vector database, and performs semantic search using LangChain.

Setup
*pip install -r requirements.txt*


Create .env file:

*HF_TOKEN=your_huggingface_token*

Run
*python main.py*

Example Query
*vector_store.similarity_search("What was Nike's revenue in 2023?")*

Features
1. PDF loading
2. Text chunking
3. Embeddings
4. Vector storage
5. Similarity search