"""Generate a SMALL SYNTHETIC demo dataset in the same file formats as the real ones.

    python scripts/make_sample_data.py [--out data_sample] [--resumes-per-category 40]

This is only for smoke-testing the pipeline. Replace the files in data/onet, data/resume and
data/career with the real O*NET database, Kaggle resume dataset and Kaggle career dataset, then
re-run `python scripts/build_artifacts.py`.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np

RIASEC = ["Realistic", "Investigative", "Artistic", "Social", "Enterprising", "Conventional"]
WORKSTYLES = {  # element -> Big Five trait letter
    "Innovation": "O", "Analytical Thinking": "O", "Dependability": "C", "Attention to Detail": "C",
    "Achievement/Effort": "C", "Persistence": "C", "Integrity": "C", "Leadership": "E", "Social Orientation": "E",
    "Initiative": "E", "Cooperation": "A", "Concern for Others": "A", "Stress Tolerance": "S",
    "Self-Control": "S", "Adaptability/Flexibility": "S", "Independence": "O",
}
SOFT_DEFAULT = ["Critical Thinking", "Active Listening", "Reading Comprehension", "Complex Problem Solving"]


def occ(soc, title, desc, zone, holland, traits, tech, knowledge, hardskills, soft=()):
    return dict(soc=soc, title=title, desc=desc, zone=zone, holland=holland, traits=traits, tech=tech,
                knowledge=knowledge, hardskills=hardskills, soft=list(SOFT_DEFAULT) + list(soft))


OCCUPATIONS = [
    occ("15-2051.00", "Data Scientists", "Develop and implement statistical and machine learning methods to extract insight from data.",
        5, "IAC", dict(O=.25, C=.1, E=-.1, A=-.05, S=.05),
        ["Python", "R", "Structured query language SQL", "pandas", "Scikit-learn", "TensorFlow", "Tableau", "Jupyter Notebook",
         "Apache Spark", "Git"], ["Mathematics", "Computers and Electronics"], ["Programming", "Systems Analysis"],
        ["Writing", "Speaking"]),
    occ("15-2051.01", "Business Intelligence Analysts", "Produce financial and market intelligence by querying data and building dashboards.",
        4, "CIE", dict(O=.05, C=.2, E=0, A=0, S=.05),
        ["Structured query language SQL", "Tableau", "Microsoft Power BI", "Microsoft Excel", "Python", "Google Analytics"],
        ["Mathematics", "Computers and Electronics", "Administration and Management"], ["Systems Analysis"], ["Writing", "Speaking"]),
    occ("15-1252.00", "Software Developers", "Research, design and develop computer and network software or specialised utility programs.",
        4, "IRC", dict(O=.15, C=.15, E=-.1, A=0, S=0),
        ["Java", "Python", "JavaScript", "Git", "Structured query language SQL", "Docker", "Representational state transfer REST",
         "Atlassian JIRA", "Object oriented programming"], ["Computers and Electronics", "Engineering and Technology"],
        ["Programming", "Systems Analysis", "Troubleshooting"]),
    occ("15-1254.00", "Web Developers", "Design, create and modify websites, analyse user needs and implement content and graphics.",
        3, "ICA", dict(O=.15, C=.1, E=-.05, A=0, S=0),
        ["HTML", "Cascading style sheets CSS", "JavaScript", "React", "Node.js", "Git", "TypeScript", "Bootstrap"],
        ["Computers and Electronics", "Design", "Communications and Media"], ["Programming", "Technology Design"]),
    occ("15-1242.00", "Database Administrators", "Administer, test and implement computer databases, applying knowledge of database management systems.",
        4, "CIR", dict(O=-.05, C=.25, E=-.15, A=0, S=.1),
        ["Structured query language SQL", "Oracle PL/SQL", "PostgreSQL", "MySQL", "Linux", "Python", "MongoDB"],
        ["Computers and Electronics", "Mathematics"], ["Systems Analysis", "Troubleshooting"]),
    occ("15-1212.00", "Information Security Analysts", "Plan and carry out security measures to protect an organisation's computer networks and systems.",
        4, "ICR", dict(O=.05, C=.25, E=-.1, A=-.05, S=.15),
        ["Wireshark", "Kali Linux", "Python", "Linux", "Cisco firewalls", "Splunk SIEM", "Network intrusion detection"],
        ["Computers and Electronics", "Telecommunications"], ["Systems Evaluation", "Troubleshooting"]),
    occ("15-1244.00", "Network and Computer Systems Administrators", "Install, configure and maintain an organisation's local area networks and servers.",
        4, "RIC", dict(O=-.05, C=.2, E=-.05, A=0, S=.15),
        ["Cisco Systems IOS", "Linux", "Microsoft Windows Server", "Bash shell scripting", "TCP/IP", "VMware"],
        ["Computers and Electronics", "Telecommunications"], ["Troubleshooting", "Systems Evaluation"]),
    occ("15-1253.00", "Software Quality Assurance Analysts and Testers", "Develop and execute software tests to identify problems and ensure quality.",
        4, "ICR", dict(O=0, C=.3, E=-.1, A=0, S=.05),
        ["Selenium", "Atlassian JIRA", "Structured query language SQL", "JUnit", "Postman API testing", "Python", "Agile methodology"],
        ["Computers and Electronics"], ["Quality Control Analysis", "Troubleshooting"]),
    occ("15-1299.08", "Computer Systems Engineers/Architects", "Design and develop solutions to complex cloud and infrastructure problems.",
        4, "IRC", dict(O=.1, C=.15, E=0, A=0, S=.1),
        ["Amazon Web Services AWS", "Docker", "Kubernetes", "Linux", "Terraform", "Jenkins CI/CD", "Python", "Git", "Microsoft Azure"],
        ["Computers and Electronics", "Engineering and Technology"], ["Systems Analysis", "Technology Design", "Programming"]),
    occ("15-1221.00", "Computer and Information Research Scientists", "Conduct research into fundamental computer and information science.",
        5, "IRA", dict(O=.3, C=.1, E=-.15, A=-.05, S=0),
        ["Python", "C++", "PyTorch", "TensorFlow", "MATLAB", "Git", "Linux", "Natural language processing"],
        ["Mathematics", "Computers and Electronics", "Engineering and Technology"], ["Programming", "Science", "Systems Analysis"],
        ["Writing"]),
    occ("27-1024.00", "Graphic Designers", "Design or create graphics to meet specific commercial or promotional needs.",
        4, "AER", dict(O=.3, C=.05, E=.05, A=.05, S=0),
        ["Adobe Photoshop", "Adobe Illustrator", "Adobe InDesign", "Figma", "Canva", "Typography"],
        ["Design", "Communications and Media", "Sales and Marketing"], ["Technology Design"], ["Persuasion"]),
    occ("15-1255.00", "Web and Digital Interface Designers", "Design digital user interfaces or websites, developing and testing layouts and navigation.",
        4, "AIE", dict(O=.3, C=.05, E=0, A=.05, S=0),
        ["Figma", "HTML", "Cascading style sheets CSS", "Adobe XD", "Wireframing", "User experience research", "Usability testing"],
        ["Design", "Computers and Electronics", "Communications and Media"], ["Technology Design"], ["Social Perceptiveness"]),
    occ("11-2021.00", "Marketing Managers", "Plan, direct or coordinate marketing policies and programs.",
        4, "EAS", dict(O=.15, C=.1, E=.3, A=.05, S=.1),
        ["Google Analytics", "Search engine optimization SEO", "Salesforce CRM", "Microsoft Excel", "Social media marketing",
         "Google Ads"], ["Sales and Marketing", "Administration and Management", "Communications and Media"],
        ["Operations Analysis"], ["Persuasion", "Negotiation", "Management of Personnel Resources"]),
    occ("13-1161.00", "Market Research Analysts and Marketing Specialists", "Research conditions in local, regional or national markets to determine potential sales.",
        4, "ICE", dict(O=.1, C=.15, E=0, A=0, S=0),
        ["IBM SPSS Statistics", "Microsoft Excel", "Tableau", "Structured query language SQL", "Google Analytics", "R"],
        ["Mathematics", "Sales and Marketing", "Communications and Media"], ["Systems Analysis"], ["Writing", "Speaking"]),
    occ("13-2011.00", "Accountants and Auditors", "Examine, analyse and interpret accounting records to prepare financial statements.",
        4, "CEI", dict(O=-.1, C=.35, E=-.05, A=0, S=.05),
        ["Microsoft Excel", "Intuit QuickBooks", "SAP", "Tally accounting software", "Oracle Hyperion", "Auditing"],
        ["Economics and Accounting", "Mathematics", "Clerical"], ["Quality Control Analysis"], ["Writing"]),
    occ("13-2051.00", "Financial and Investment Analysts", "Conduct quantitative analyses of information affecting investment programs.",
        4, "ICE", dict(O=.05, C=.25, E=0, A=-.05, S=.1),
        ["Microsoft Excel", "Bloomberg Terminal", "Financial modeling", "Structured query language SQL", "Python", "Valuation"],
        ["Economics and Accounting", "Mathematics", "Administration and Management"], ["Systems Analysis", "Operations Analysis"],
        ["Judgment and Decision Making"]),
    occ("13-1082.00", "Project Management Specialists", "Analyse and coordinate the schedule, budget and procedures of an organisation's projects.",
        4, "ECS", dict(O=0, C=.25, E=.15, A=.1, S=.1),
        ["Microsoft Project", "Atlassian JIRA", "Agile methodology", "Microsoft Excel", "Asana", "Scrum"],
        ["Administration and Management", "Personnel and Human Resources"], ["Operations Analysis"],
        ["Coordination", "Time Management", "Speaking", "Writing"]),
    occ("15-1211.00", "Computer Systems Analysts", "Analyse science, engineering and business problems to design computer systems.",
        4, "ICE", dict(O=.05, C=.15, E=0, A=.05, S=.05),
        ["Structured query language SQL", "Microsoft Excel", "Atlassian JIRA", "Unified modeling language UML", "Agile methodology",
         "Business analysis", "Microsoft Visio"], ["Computers and Electronics", "Administration and Management"],
        ["Systems Analysis", "Systems Evaluation"], ["Writing", "Speaking"]),
    occ("13-1071.00", "Human Resources Specialists", "Recruit, screen and interview job applicants and perform other personnel duties.",
        4, "ESC", dict(O=0, C=.15, E=.15, A=.3, S=.1),
        ["Workday HRIS", "Applicant tracking systems", "Microsoft Excel", "Payroll software", "LinkedIn Recruiter"],
        ["Personnel and Human Resources", "Customer and Personal Service", "Administration and Management"], [],
        ["Speaking", "Persuasion", "Social Perceptiveness", "Negotiation"]),
    occ("29-1141.00", "Registered Nurses", "Assess patient health problems and needs and provide and coordinate patient care.",
        3, "SIR", dict(O=0, C=.2, E=.1, A=.35, S=.25),
        ["Electronic medical record EMR software", "Medical terminology", "Patient monitoring systems"],
        ["Medicine and Dentistry", "Psychology", "Customer and Personal Service"], ["Science", "Monitoring"],
        ["Service Orientation", "Social Perceptiveness", "Speaking"]),
    occ("25-1021.00", "Computer Science Teachers, Postsecondary", "Teach courses in computer science at the college level.",
        5, "SIA", dict(O=.15, C=.15, E=.1, A=.2, S=.1),
        ["Python", "Java", "Moodle learning management", "Git", "Microsoft PowerPoint"],
        ["Education and Training", "Computers and Electronics", "Mathematics"], ["Programming"],
        ["Instructing", "Speaking", "Writing", "Learning Strategies"]),
    occ("17-2141.00", "Mechanical Engineers", "Perform engineering duties in planning and designing tools, engines and machines.",
        4, "RIC", dict(O=.05, C=.2, E=-.05, A=0, S=.05),
        ["Autodesk AutoCAD", "SolidWorks", "MATLAB", "ANSYS", "Microsoft Excel", "CATIA"],
        ["Engineering and Technology", "Mathematics", "Design", "Production and Processing"], ["Science", "Technology Design"]),
    occ("17-2072.00", "Electronics Engineers", "Design electronic components, software and systems for industrial and commercial applications.",
        4, "IRC", dict(O=.1, C=.2, E=-.1, A=0, S=.05),
        ["Arduino microcontrollers", "C", "MATLAB", "Altium PCB design", "Python", "Embedded C"],
        ["Engineering and Technology", "Mathematics", "Computers and Electronics"], ["Technology Design", "Troubleshooting"]),
    occ("43-4051.00", "Customer Service Representatives", "Interact with customers to provide information, handle complaints and process orders.",
        2, "ECS", dict(O=-.05, C=.1, E=.2, A=.3, S=.25),
        ["Salesforce CRM", "Zendesk help desk", "Microsoft Office", "Customer relationship management"],
        ["Customer and Personal Service", "Clerical", "Sales and Marketing"], [],
        ["Service Orientation", "Speaking", "Active Listening", "Social Perceptiveness"]),
    occ("27-3042.00", "Technical Writers", "Write technical materials such as equipment manuals and how-to guides.",
        4, "AIC", dict(O=.15, C=.2, E=-.15, A=.05, S=0),
        ["Markdown", "Git", "Atlassian Confluence", "Adobe FrameMaker", "HTML"],
        ["Communications and Media", "English Language", "Computers and Electronics"], [],
        ["Writing", "Reading Comprehension", "Active Learning"]),
]

CATEGORY_MAP = {
    "Data Science": ["15-2051.00", "15-1221.00", "15-2051.01"], "Java Developer": ["15-1252.00"],
    "Web Designing": ["15-1254.00", "15-1255.00"], "Database": ["15-1242.00"],
    "Network Security Engineer": ["15-1212.00", "15-1244.00"], "Automation Testing": ["15-1253.00"],
    "DevOps Engineer": ["15-1299.08"], "Mechanical Engineer": ["17-2141.00"], "HR": ["13-1071.00"],
    "Sales": ["11-2021.00", "13-1161.00", "43-4051.00"], "Accountant": ["13-2011.00", "13-2051.00"],
    "Business Analyst": ["15-1211.00", "13-1082.00"],
}

CAREER_ROWS = [
    ("Data Scientist", "Python, Machine Learning, Statistics, SQL, Data Visualization, Pandas"),
    ("Machine Learning Engineer", "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, MLOps, Docker, Git, SQL"),
    ("AI Engineer", "Python, Deep Learning, NLP, Generative AI, PyTorch, Prompt Engineering, REST APIs"),
    ("Data Engineer", "Python, SQL, ETL, Apache Spark, Airflow, AWS, Data Warehousing, Kafka, Docker"),
    ("Data Analyst", "SQL, Excel, Tableau, Power BI, Statistics, Python, Data Cleaning, Communication"),
    ("Cloud Engineer", "AWS, Docker, Kubernetes, Terraform, Linux, CI/CD, Networking, Python"),
    ("Full Stack Developer", "JavaScript, React, Node.js, SQL, HTML, CSS, Git, REST APIs, TypeScript"),
    ("Mobile App Developer", "Kotlin, Flutter, React Native, Android, REST APIs, Git, Firebase"),
    ("Cybersecurity Analyst", "Network Security, Linux, SIEM, Ethical Hacking, Python, Incident Response"),
    ("UX Designer", "Figma, User Research, Wireframing, Prototyping, Usability Testing, Design Thinking"),
    ("Digital Marketing Specialist", "SEO, Google Analytics, Content Marketing, Social Media Marketing, Google Ads, Email Marketing"),
    ("Product Manager", "Product Strategy, Agile, Roadmapping, User Stories, Data Analysis, Communication, Stakeholder Management"),
    ("Business Analyst", "Requirements Gathering, SQL, Excel, Process Mapping, UML, Agile, Communication"),
    ("Financial Analyst", "Financial Modeling, Excel, Valuation, Accounting, Bloomberg, Forecasting"),
]


def noise(rng, s=0.25):
    return rng.normal(0, s)


def write_onet(out: Path, rng):
    d = out / "onet"
    d.mkdir(parents=True, exist_ok=True)

    def w(name, header, rows):
        with open(d / f"{name}.txt", "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
            wr.writerow(header)
            wr.writerows(rows)

    w("Occupation Data", ["O*NET-SOC Code", "Title", "Description"], [(o["soc"], o["title"], o["desc"]) for o in OCCUPATIONS])
    sk, kn, te, it, ws, jz = [], [], [], [], [], []
    eid = 1
    for o in OCCUPATIONS:
        for name in o["hardskills"] + o["soft"]:
            im = float(np.clip(3.6 + noise(rng, .35), 2.5, 4.9))
            lv = float(np.clip(4.3 + noise(rng, .5), 2.0, 6.5))
            sk += [(o["soc"], f"2.A.{eid}", name, "IM", f"{im:.2f}"), (o["soc"], f"2.A.{eid}", name, "LV", f"{lv:.2f}")]
        for name in o["knowledge"]:
            im = float(np.clip(3.9 + noise(rng, .4), 2.5, 4.9))
            lv = float(np.clip(4.6 + noise(rng, .5), 2.0, 6.5))
            kn += [(o["soc"], f"2.C.{eid}", name, "IM", f"{im:.2f}"), (o["soc"], f"2.C.{eid}", name, "LV", f"{lv:.2f}")]
        for i, ex in enumerate(o["tech"]):
            hot = "Y" if i < 3 else "N"
            dem = "Y" if i < 2 else "N"
            te.append((o["soc"], ex, f"4320{i:04d}", "Software", hot, dem))
        for r in RIASEC:
            base = 2.0
            if r[0] in o["holland"]:
                base = [6.3, 5.4, 4.6][o["holland"].index(r[0])]
            it.append((o["soc"], f"1.B.1.{r[0]}", r, "OI", f"{float(np.clip(base + noise(rng, .3), 1, 7)):.2f}"))
        for el, tr in WORKSTYLES.items():
            t = float(np.clip(0.6 + o["traits"].get(tr, 0.0) + noise(rng, .05), 0.05, 0.98))
            ws.append((o["soc"], f"1.C.{el[:3]}", el, "IM", f"{1 + 4 * t:.2f}"))
        jz.append((o["soc"], o["zone"]))
    w("Skills", ["O*NET-SOC Code", "Element ID", "Element Name", "Scale ID", "Data Value"], sk)
    w("Knowledge", ["O*NET-SOC Code", "Element ID", "Element Name", "Scale ID", "Data Value"], kn)
    w("Technology Skills", ["O*NET-SOC Code", "Example", "Commodity Code", "Commodity Title", "Hot Technology", "In Demand"], te)
    w("Interests", ["O*NET-SOC Code", "Element ID", "Element Name", "Scale ID", "Data Value"], it)
    w("Work Styles", ["O*NET-SOC Code", "Element ID", "Element Name", "Scale ID", "Data Value"], ws)
    w("Job Zones", ["O*NET-SOC Code", "Job Zone"], jz)
    rel = [("15-2051.00", "15-2051.01"), ("15-2051.00", "15-1221.00"), ("15-1252.00", "15-1254.00"),
           ("15-1252.00", "15-1253.00"), ("15-1299.08", "15-1244.00"), ("15-1212.00", "15-1244.00"),
           ("27-1024.00", "15-1255.00"), ("13-2011.00", "13-2051.00")]
    w("Related Occupations", ["O*NET-SOC Code", "Related O*NET-SOC Code", "Relatedness Tier", "Index"],
      [(a, b, "Primary-Short", i + 1) for i, (a, b) in enumerate(rel)] + [(b, a, "Primary-Short", i + 1) for i, (a, b) in enumerate(rel)])


def write_resumes(out: Path, rng, per_cat: int):
    d = out / "resume"
    d.mkdir(parents=True, exist_ok=True)
    by_soc = {o["soc"]: o for o in OCCUPATIONS}
    filler = ["communication skills", "teamwork", "problem solving", "time management"]
    degrees = ["B.Tech in Computer Science", "Bachelor of Science", "MBA", "M.Tech", "Diploma in Engineering",
               "Bachelor of Commerce", "Master of Computer Applications"]
    rows = []
    for cat, socs in CATEGORY_MAP.items():
        pool = sorted({t for s in socs for t in by_soc[s]["tech"]})
        for _ in range(per_cat):
            k = int(np.clip(rng.integers(5, 10), 3, len(pool)))
            skills = list(rng.choice(pool, size=min(k, len(pool)), replace=False)) + list(rng.choice(filler, size=2, replace=False))
            yrs = int(rng.integers(1, 12))
            title = by_soc[socs[int(rng.integers(0, len(socs)))]]["title"]
            text = (f"{cat.upper()} PROFESSIONAL\nSummary: {yrs} years of experience as {title.lower()} working on projects "
                    f"with a focus on delivery and quality.\nSkills: {', '.join(skills)}\n"
                    f"Experience: Worked as {title.lower()} using {', '.join(skills[:4])}. "
                    f"Responsible for delivering {cat.lower()} solutions, collaborating with stakeholders and documenting work.\n"
                    f"Education: {degrees[int(rng.integers(0, len(degrees)))]}")
            rows.append((cat, text))
    rng.shuffle(rows)
    with open(d / "UpdatedResumeDataSet.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["Category", "Resume"])
        wr.writerows(rows)


def write_careers(out: Path):
    d = out / "career"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "career_dataset.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["Job Role", "Skills"])
        wr.writerows(CAREER_ROWS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data_sample"))
    ap.add_argument("--resumes-per-category", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(a.seed)
    random.seed(a.seed)
    write_onet(out, rng)
    write_resumes(out, rng, a.resumes_per_category)
    write_careers(out)
    print(f"Synthetic sample data written to {out} (O*NET format, resume CSV, career CSV).")


if __name__ == "__main__":
    main()
