import sqlparse
from collections import defaultdict
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


class TextToSQLEvaluator:
    def __init__(self):
        self.smoothie = SmoothingFunction().method4
        self.clauses = ['SELECT', 'FROM', 'WHERE', 'GROUP BY', 'ORDER BY', 'HAVING', 'LIMIT']

    def extract_sql_components(self, query):
        parsed = sqlparse.parse(query)[0]
        tokens = [token for token in parsed.tokens if not token.is_whitespace]

        components = defaultdict(str)
        current_clause = None

        for token in tokens:
            upper_value = token.value.upper()
            if upper_value in self.clauses:
                current_clause = upper_value
                components[current_clause] = ''
            elif current_clause:
                components[current_clause] += token.value

        return components

    def component_matching(self, pred_query, gold_query):
        pred_components = self.extract_sql_components(pred_query)
        gold_components = self.extract_sql_components(gold_query)

        match_counts = {clause: 0 for clause in self.clauses}
        total_counts = {clause: 0 for clause in self.clauses}

        for clause in self.clauses:
            pred = pred_components.get(clause, '').strip()
            gold = gold_components.get(clause, '').strip()
            total_counts[clause] += 1
            if pred == gold:
                match_counts[clause] += 1

        accuracies = {clause: (match_counts[clause] / total_counts[clause]) for clause in self.clauses}
        overall_accuracy = sum(match_counts.values()) / sum(total_counts.values())

        return accuracies, overall_accuracy

    def compute_bleu(self, pred_query, gold_query):
        pred_tokens = pred_query.strip().split()
        gold_tokens = gold_query.strip().split()

        bleu_score = sentence_bleu([gold_tokens], pred_tokens, smoothing_function=self.smoothie)
        return bleu_score

    def evaluate(self, pred_query, gold_query):
        clause_acc, overall_clause_acc = self.component_matching(pred_query, gold_query)
        bleu_score = self.compute_bleu(pred_query, gold_query)

        return {
            "clause_wise_accuracy": clause_acc,
            "overall_clause_accuracy": overall_clause_acc,
            "bleu_score": bleu_score
        }