from setting import verification_prompt_template, get_rank_model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import trim_messages
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


model = get_rank_model()


## yêu cầu model xác định tính chính xác của câu trả lời
verification_prompt = PromptTemplate(
    template=verification_prompt_template, 
    input_variables=["question", "answer", "context"]
)

verification_chain = verification_prompt | model | StrOutputParser()

