from dotenv import load_dotenv
from youtube_transcript_api  import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI , OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


#step 1- fethc the you tube transcript
#=========================================
video_id = "Gfr50f6ZBvo"

try:
    ytt_api = YouTubeTranscriptApi()
    transcript_list = ytt_api.fetch(video_id, languages=['en'])
    transcript_text = " ".join([entry.text for entry in transcript_list])
    print("Transcript retrieved successfully.")
   # print(transcript_text[:500])  # Print the first 500 characters of the transcript
except TranscriptsDisabled:
    print("Transcripts are disabled for this video.")



#step 1- Chunking the transcript
#=========================================

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.create_documents([transcript_text])
print(len(chunks))  # Print the number of chunks created
#print(chunks[0])

#Step3 -Indexing-  Create Embeddings and store them in Vector DB
#=========================================

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = FAISS.from_documents(chunks, embeddings)
#
# print(vector_store.index_to_docstore_id)
#print(vector_store.get_by_ids(['dc9478c9-f02a-4051-b6a0-a04aef4c470f']))

#Step 4 - Build the Retriver to fethc th data from Vector DB
#=========================================

retriever = vector_store.as_retriever(search_type = "similarity" ,search_kwargs={"k": 3})

#print(retriever.invoke("Whats is deepmind?"))

#Step 5 - Augmentation - We will build one Prompt template.

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)

def format_docs(similiar_context_from_db):
   context = "\n\n".join(doc.page_content for doc in similiar_context_from_db)
   return context

parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

parser = StrOutputParser()

main_chian = parallel_chain |prompt | llm | parser

print(main_chian.invoke("What is deepmind?"))


