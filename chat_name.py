from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
import os
from langsmith import traceable

class NameStruct(BaseModel):
    name : str = Field(description="Name of the conversation")

chat_parser = PydanticOutputParser(pydantic_object=NameStruct)

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
llm = HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2",task="text-generation")
model = ChatHuggingFace(llm=llm)

chat_prompt = PromptTemplate(
    template="You are chat name definer model give me the chat name for given conversation with given format \n conversation: \n {message_history} \n format: {format_instructions}",
    input_variables=['message_history'],
    partial_variables={'format_instructions':chat_parser.get_format_instructions()}
)

chat_chain = chat_prompt | model | chat_parser

@traceable(name="chat_name_creator")
def get_chat_name(message_history):
    result = chat_chain.invoke({'message_history':message_history})
    return result.name