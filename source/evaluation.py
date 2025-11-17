import evaluate

def evaluate_model(predictions, test_references):
    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")


    blue_score = bleu.compute(predictions=predictions, references=[[r] for r in test_references])
    rouge_score = rouge.compute(predictions=predictions, references=test_references)

    print(f"BLEU score: {blue_score['bleu']}")
    print(f"ROUGE-L score: {rouge_score['rougeL']}") 

    return rouge_score['rougeL'], blue_score['bleu']