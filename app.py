
import ollama

MODEL_NAME = "gemma3:1b"


SYSTEM_PROMPT = """

You are an AI assistant that analyzes meeting notes.

Your task is to read meeting notes and extract structured information.

For each set of notes, produce the following sections:

Summary:
A short paragraph summarizing the main discussion.

Topics:
A bullet list of the main topics discussed in the meeting.

Decisions:
A bullet list of decisions that were made during the meeting.

Action Items:
A bullet list of tasks that need to be completed.
Each task should include the responsible person if mentioned.

Keep the response clear, structured, and concise.
Always use the exact section titles:
Summary, Topics, Decisions, Action Items.

"""

#zero shot prompting (no example)
def zero_shot(notes):

    messages = [

        {"role": "system", "content": SYSTEM_PROMPT},

        {"role": "user", "content": notes}

    ]


    response = ollama.chat(model=MODEL_NAME, messages=messages)

    return response["message"]["content"]


#few-shot prompting with example
def few_shot(notes):

    messages = [

        {"role": "system", "content": SYSTEM_PROMPT},


        {

            "role": "user",

            "content": "Meeting notes: Team plans to launch new app. Omar prepares design."

        },


        {

            "role": "assistant",

            "content": """

Summary: The team discussed launching a new app.


Topics:

- App launch


Decisions:

- Proceed with launch planning


Action Items:

- Omar → Prepare design

"""

        },


        {"role": "user", "content": notes}

    ]


    response = ollama.chat(model=MODEL_NAME, messages=messages)

    return response["message"]["content"]


#chain of thought 
def cot(notes):

    messages = [

        {

            "role": "system",

            "content": SYSTEM_PROMPT + """

Think step-by-step:


1 Identify topics

2 Identify decisions

3 Extract action items

4 Write summary

"""

        },


        {"role": "user", "content": notes}

    ]


    response = ollama.chat(model=MODEL_NAME, messages=messages)

    return response["message"]["content"]