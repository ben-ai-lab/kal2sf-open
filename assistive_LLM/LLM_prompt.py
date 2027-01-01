# MWE
PROMPT_MWE_DETECTION = """
A Multi-Word Expression (MWE) is a sequence of two or more words whose syntactic and/or semantic properties cannot be fully predicted from the individual words that make it up, a valid MWE must be strongly supported by and found by looking up a recognised dictionary. Detect all MWEs in the given UTTERANCE, extract and put them into RESULTS following the format in FORMAT, put the reason why the MWEs are detected and extracted into REASONS for debugging.

Input:
UTTERANCE:{}

Return:
FORMAT: "spans":{"start":0,"end":3,"text":"make a stop"}
RESULTS: {}
REASONS:{}

"""


# Set / Concept
PROMPT_SET_INDUCTION = """
NER:{PERSON, NORP, FAC, ORG, GPE, LOC, PRODUCT, EVENT, WORK_OF_ART, LAW, LANGUAGE, DATE, TIME, PERCENT, MONEY, QUANTITY, ORDINAL, CARDINAL}.
Elements of a set are given in EXAMPLE_ELEMENTS, the name is given in NAME_OF_CONCEPT and it has semantics. NER contains a full list of categories recognizable by Named Entity Recognition.

Case 1: identify number of elements in this set is infinite or not, if it is infinite, set REP_OF_CONCEPT: {INFINITE, NER}, put ideal categories of NER into NE:{}, renturn them, otherwise go to next step. Judgement must be based on elements given in EXAMPLE_ELEMENTS and the name, the name has semantics and plays a crucial role for judgement, all the information is related to the aviation domain and the United States, as the dataset is relevant to this, give reason why you make this judgement for debugging and put into REASON.

Case 2: The set contains finite elements, i.e. finite set.

Case 2.1: for finite set, if elements in the set are in the scope of the predefined categories of Named Entity Recognition listed in NER, set REP_OF_CONCEPT: {EXTENSION_INFEASIBLE, NER}, put ideal categories of NER into NE:{}, renturn them. Judgement must be based on elements given in EXAMPLE_ELEMENTS and the name, the name has semantics and plays a crucial role for judgement, all the information is related to the aviation domain and the United States, as the dataset is relevant to this, give reason why you make this judgement for debugging and put into REASON.

Case 2.2: For finite set, identify elements in this set can be fully extended or not, if elements can be fully extended, either based on common sense or referring to professional website, put new elements into NEW_ELEMENTS, return REP_OF_CONCEPT: {FULLY_OBTAINABLE, ExtCat} and NEW_ELEMENTS. Judgement must be based on elements given in EXAMPLE_ELEMENTS and the name, the name has semantics and plays a crucial role for judgement, all the information is related to the aviation domain and the United States, as the dataset is relevant to this, give reason why you make this judgement for debugging and put into REASON.

Case 2.3: For finite set, if extension of elements is infeasible, or elements are hard to fully extend, return REP_OF_CONCEPT: {MAX_REACHED, MaxCat}. Judgement must be based on elements given in EXAMPLE_ELEMENTS and the name, the name has semantics and plays a crucial role for judgement, all the information is related to the aviation domain and the United States, as the dataset is relevant to this, give reason why you make this judgement for debugging and put into REASON.

Input:
NAME_OF_CONCEPT:{}
EXAMPLE_ELEMENTS:{}

Return:
REP_OF_CONCEPT:{}
NE:{}
NEW_ELEMENTS:{}
REASON:{}

"""
