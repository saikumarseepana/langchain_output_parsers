from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

# prompt 1

template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"]
)

# prompt 2

template2 = PromptTemplate(
    template = "Write a 5 line summary on the given text \n {text}",
    input_variables=["text"]
)

prompt1 = template1.invoke({'topic': "black hole"})


result = model.invoke(prompt1)

prompt2 = template2.invoke({'text': result.content})

final_result = model.invoke(prompt2)

print(final_result.content)