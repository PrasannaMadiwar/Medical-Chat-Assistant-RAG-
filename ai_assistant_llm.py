from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv 
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough
import os
from langchain_chroma import Chroma
from langchain_classic.retrievers import ContextualCompressionRetriever 
from langchain_classic.retrievers.document_compressors import LLMChainExtractor  
from langchain_core.output_parsers import StrOutputParser   


load_dotenv()

llm = HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2", task='text-generation')
model = ChatHuggingFace(llm=llm)
embedding = HuggingFaceEmbeddings(model_name="wardydev/toolify-text-embedding-001")


vectorstore = Chroma(
    embedding_function=embedding,
    persist_directory="medical_assistant",      
    collection_name='cures'
)


retriver = vectorstore.as_retriever(
    search_kwargs={'k':5,'lambda_mult':0},
    search_type='mmr',

)

compressor = LLMChainExtractor.from_llm(llm=model)
prompt1 = PromptTemplate(template="this are the responses from vectore store make tis retriver ouput deatilaed and should have proper cntext\n{input}",
                         input_variables=['input'])

retriver1 = ContextualCompressionRetriever(
    base_retriever =  retriver,
    base_compressor=compressor,
)

parser = StrOutputParser()

def format_docs(docs):
    context_text = "\n\n".join(doc.page_content for doc in docs)
    return context_text

parallel_chain = RunnableParallel({
    "context" : retriver1 | RunnableLambda(format_docs),
    "query" : RunnablePassthrough()
})

prompt1 = PromptTemplate(
    template="You are a Medical chat assistant that gives cure on the basis of user query and the context given by the user, Don't mention any medicine name u just give the cures that can be done at home or without doctor, also mention that for any medicine take suggestions from doctor, suggestions should be in the simple english understandble language by anyone no technical depth in cure explanation \n context->{context} \n query->{query} \n  if context is not enough direclty say i dont know or try with clear input",
    input_variables=['context','query']
)

prompt2 = PromptTemplate(
    template= "you will get response from the medical assistant, you should avoid the name of any medicine without doctors suggestion also remove if any medicine is oresenet in the response, and format the response in good textual by removing the extra symbols \n {response}",
    input_variables=['response']
)

import re
def clean_text(text: str) -> str:

    text = re.sub(r'[*_`>#]', '', text)
    text = text.replace('\\n', ' ')
    text = text.replace('\n', ' ')
    text = re.sub(r'[-•]+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


chain = parallel_chain | prompt1 | model | prompt2 | model | parser 

def get_suggestion(query):
    return chain.invoke(query)