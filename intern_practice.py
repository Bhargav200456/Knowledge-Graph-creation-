import os
import logging
from typing import List, Optional, Tuple
from pydantic import BaseModel
from docx import Document as DocxDocument
import fitz  # PyMuPDF
import re
from neo4j import GraphDatabase
import openai
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# Initialize logging configuration
logging.basicConfig(level=logging.INFO)

# Neo4j connection setup
NEO4J_URI = ""
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = ""

# OpenAI API setup
OPENAI_API_KEY = "sk"
openai.api_key = OPENAI_API_KEY

# Neo4j driver configuration
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

# Data models
class Property(BaseModel):
    key: str
    value: str

class Node(BaseModel):
    id: str
    type: str
    properties: Optional[List[Property]] = []

class Relationship(BaseModel):
    source: Node
    target: Node
    type: str
    properties: Optional[List[Property]] = []

class KnowledgeGraph(BaseModel):
    nodes: List[Node] = []
    rels: List[Relationship] = []

# Utility functions
def format_property_key(s: str) -> str:
    """Format property key to camelCase."""
    words = s.split()
    if not words:
        return s
    first_word = words[0].lower()
    capitalized_words = [word.capitalize() for word in words[1:]]
    return "".join([first_word] + capitalized_words)

def props_to_dict(props) -> dict:
    """Convert properties to a dictionary."""
    return {format_property_key(p.key): p.value for p in props} if props else {}

def extract_year_range(text: str) -> Tuple[str, str]:
    """Extract start and end year from text."""
    years = re.findall(r'\b(19|20)\d{2}\b', text)
    if len(years) >= 2:
        return (years[0], years[1])
    return (years[0] if years else 'Unknown', 'Unknown')

def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from PDF file."""
    with fitz.open(file_path) as doc:
        return "\n".join(page.get_text() for page in doc)

def extract_text_from_docx(file_path: str) -> str:
    """Extract text from DOCX file."""
    doc = DocxDocument(file_path)
    return "\n".join(para.text for para in doc.paragraphs)

def extract_text_from_txt(file_path: str) -> str:
    """Extract text from TXT file."""
    with open(file_path, 'r') as file:
        return file.read()

def call_openai_api(content: str) -> str:
    """Call OpenAI API to extract insights from resume content."""
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "You are an AI language model that provides insights from resume content."},
            {"role": "user", "content": content}
        ],
        max_tokens=200
    )
    return response.choices[0].message['content'].strip()

def extract_and_store_graph(document_content: str) -> KnowledgeGraph:
    """Extract and store knowledge graph from resume content."""
    lines = document_content.split("\n")
    extracted_nodes = []
    extracted_rels = []

    current_section = None
    person_name = next((line.strip() for line in lines if line.strip()), None)
    if not person_name:
        raise ValueError("Could not detect the person's name from the resume.")

    person_node = Node(id=person_name, type="Person")
    extracted_nodes.append(person_node)

    seen_nodes = {person_name}
    university_node_ids = set()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("Objective"):
            current_section = "Objective"
        elif line.startswith("Education"):
            current_section = "Education"
        elif line.startswith("Experience"):
            current_section = "Experience"
        elif line.startswith("Skills"):
            current_section = "Skills"
        elif line.startswith("Projects"):
            current_section = "Projects"
        elif current_section == "Education" and line:
            # Improved extraction pattern for education details
            # Example formats:
            # "Bachelor of Science in Computer Science, Stanford University, 2010 - 2014"
            # "Master of Business Administration - Harvard Business School - 2015 to 2017"
            parts = re.split(r',|\s-\s| to | - ', line)
            parts = [part.strip() for part in parts if part.strip()]

            if len(parts) >= 2:
                degree = parts[0]
                # Try to extract university as the next part if possible
                university = parts[1] if len(parts) > 1 else 'Unknown'
                start_year, end_year = extract_year_range(line)
                if "Unknown" in [degree, start_year, end_year] or university == "Unknown":
                    continue

                # Add degree node
                if degree not in seen_nodes:
                    node = Node(id=degree, type="Degree", properties=[
                        Property(key="startYear", value=start_year),
                        Property(key="endYear", value=end_year)
                    ])
                    extracted_nodes.append(node)
                    seen_nodes.add(degree)
                    rel = Relationship(source=person_node, target=node, type="HasDegree")
                    extracted_rels.append(rel)

                # Add university node
                if university not in university_node_ids and university != "Unknown":
                    university_node = Node(id=university, type="University")
                    extracted_nodes.append(university_node)
                    university_node_ids.add(university)
                    # Link degree to university
                    degree_node = next((n for n in extracted_nodes if n.id == degree and n.type == "Degree"), None)
                    if degree_node:
                        university_rel = Relationship(source=university_node, target=degree_node, type="Offered")
                        extracted_rels.append(university_rel)

        elif current_section == "Experience" and line and " at " in line:
            job_title, company = map(str.strip, line.split(" at "))
            job_title = re.sub(r"\([^()]*\)", "", job_title).strip()
            company_node_id = f"Company_{company}"
            if "Unknown" in [company, job_title]:
                continue
            if company_node_id not in seen_nodes:
                node = Node(id=company_node_id, type="Company")
                extracted_nodes.append(node)
                seen_nodes.add(company_node_id)
            rel = Relationship(source=person_node, target=Node(id=company_node_id, type="Company"), type=f"WorkedAs:{job_title}")
            extracted_rels.append(rel)
        elif current_section == "Skills" and line:
            skills = [skill.strip() for skill in line.split(",")]
            year = extract_year_range(document_content)[0]
            if "Unknown" in [year] or any("Unknown" in skill for skill in skills):
                continue
            for skill in skills:
                if skill not in seen_nodes:
                    node = Node(id=skill, type="Skill", properties=[
                        Property(key="yearLearned", value=year)
                    ])
                    extracted_nodes.append(node)
                    seen_nodes.add(skill)
                rel = Relationship(source=person_node, target=Node(id=skill, type="Skill"), type="HasSkill")
                extracted_rels.append(rel)
        elif current_section == "Projects" and line:
            project = line.strip()
            if "Unknown" in [project]:
                continue
            if project not in seen_nodes:
                node = Node(id=project, type="Project")
                extracted_nodes.append(node)
                seen_nodes.add(project)
                rel = Relationship(source=person_node, target=node, type="WorkedOn")
                extracted_rels.append(rel)

    return KnowledgeGraph(nodes=extracted_nodes, rels=extracted_rels)


def merge_graphs(merged_graph: KnowledgeGraph, new_graph: KnowledgeGraph) -> KnowledgeGraph:
    """Merge new graph into the existing graph."""
    existing_nodes = {node.id for node in merged_graph.nodes}
    existing_rels = {(rel.source.id, rel.target.id, rel.type) for rel in merged_graph.rels}
    
    for node in new_graph.nodes:
        if node.id not in existing_nodes:
            merged_graph.nodes.append(node)
            existing_nodes.add(node.id)
    
    for rel in new_graph.rels:
        if (rel.source.id, rel.target.id, rel.type) not in existing_rels:
            merged_graph.rels.append(rel)
            existing_rels.add((rel.source.id, rel.target.id, rel.type))
    
    return merged_graph

def store_graph_in_neo4j(knowledge_graph: KnowledgeGraph):
    """Store the knowledge graph in the Neo4j database."""
    def create_node(tx, node: Node):
        properties = props_to_dict(node.properties)
        query = f"CREATE (n:{node.type} {{ id: $id"
        parameters = {'id': node.id}
        if properties:
            query += ", " + ", ".join([f"{key}: ${key}" for key in properties.keys()])
            parameters.update(properties)
        query += " })"
        logging.info(f"Executing query: {query} with parameters {parameters}")
        tx.run(query, **parameters)

    def create_relationship(tx, rel: Relationship):
        properties = props_to_dict(rel.properties)
        query = (
            f"MATCH (source {{ id: $source_id }}), (target {{ id: $target_id }}) "
            f"CREATE (source)-[:{rel.type}"
        )
        parameters = {'source_id': rel.source.id, 'target_id': rel.target.id}
        if properties:
            query += " {"
            query += ", ".join([f"{key}: ${key}" for key in properties.keys()])
            query += "}"
            parameters.update(properties)
        query += "]->(target)"
        logging.info(f"Executing query: {query} with parameters {parameters}")
        tx.run(query, **parameters)

    with driver.session() as session:
        for node in knowledge_graph.nodes:
            session.write_transaction(create_node, node)
        for rel in knowledge_graph.rels:
            session.write_transaction(create_relationship, rel)

def print_visualization_cypher_query():
    """Print the Cypher query to visualize the knowledge graph."""
    cypher_query = "MATCH (n)-[r]->(m) RETURN n, r, m"
    logging.info(f"Cypher query to visualize the knowledge graph: {cypher_query}")
    print(f"Cypher query to visualize the knowledge graph: {cypher_query}")

def process_resume(file_path: str) -> KnowledgeGraph:
    """Process a single resume file and return the knowledge graph."""
    if not os.path.exists(file_path):
        logging.warning(f"File not found: {file_path}")
        return KnowledgeGraph()
    
    if file_path.endswith('.pdf'):
        text_content = extract_text_from_pdf(file_path)
    elif file_path.endswith('.docx'):
        text_content = extract_text_from_docx(file_path)
    elif file_path.endswith('.txt'):
        text_content = extract_text_from_txt(file_path)
    else:
        logging.warning(f"Unsupported file format: {file_path}")
        return KnowledgeGraph()
    
    return extract_and_store_graph(text_content)

def process_resumes(file_paths: List[str]) -> KnowledgeGraph:
    """Process multiple resumes and merge the extracted knowledge graphs."""
    merged_graph = KnowledgeGraph()
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(process_resume, file_path): file_path for file_path in file_paths}
        for future in tqdm(as_completed(futures), total=len(file_paths), desc="Processing resumes"):
            file_path = futures[future]
            try:
                knowledge_graph = future.result()
                merged_graph = merge_graphs(merged_graph, knowledge_graph)
                logging.info(f"Successfully extracted the graph from {file_path}.")
            except Exception as e:
                logging.error(f"Error processing file {file_path}: {str(e)}")

    store_graph_in_neo4j(merged_graph)
    print_visualization_cypher_query()
    return merged_graph

# Example usage
if __name__ == "__main__":
    file_paths = [
       r"C:\Users\bhargav kn\OneDrive\Documents\python\internship\mark.txt",
        r"C:\Users\bhargav kn\OneDrive\Documents\python\internship\alice.pdf",
        r"C:\Users\bhargav kn\OneDrive\Documents\python\internship\emily.docx"
    ]
    merged_graph = process_resumes(file_paths)

    # Extract and print insights for each resume
    for file_path in file_paths:
        if os.path.exists(file_path):
            if file_path.endswith('.pdf'):
                content = extract_text_from_pdf(file_path)
            elif file_path.endswith('.docx'):
                content = extract_text_from_docx(file_path)
            elif file_path.endswith('.txt'):
                content = extract_text_from_txt(file_path)
            else:
                continue

            insights = call_openai_api(content)
            print(f"Insights for {file_path}:\n{insights}\n")
    
