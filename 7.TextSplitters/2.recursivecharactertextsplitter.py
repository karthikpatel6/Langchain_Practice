from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """Space Exploration is the ongoing discovery and exploration of celestial structures in outer space by means of continuously evolving and growing space technology. While the study of space is carried out mainly by astronomers with telescopes, the physical exploration of space is conducted both by unmanned robotic space probes and human spaceflight. Space exploration has often been used as a proxy competition for geopolitical rivalries such as the Cold War, but has also served as a unifying goal for humanity.
"""
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 200,
    chunk_overlap = 20
)

result = splitter.split_text(text)
print(result)