import asyncio
from router.router import route_question
from parallel.map_reduce import decompose_question, parallel_process, sequential_process, synthesize_answers
from reflection.producer import reflection_loop

async def main():
    # 1. Input user question
    question = input("Please enter your research question: ")
    print("\n===== 1. Routing =====")
    route_result = await route_question(question)
    print(f"Classification result: {route_result['domain']}")
    if route_result["should_refuse"]:
        print("Question refused: This is a malicious/invalid request and cannot be answered.")
        return

    # 2. Decompose the question
    print("\n===== 2. Question Decomposition =====")
    sub_questions = await decompose_question(question)
    print(f"Sub-questions decomposed: {sub_questions}")

    # 3. Parallel vs sequential time comparison
    print("\n===== 3. Parallel vs Sequential Time Comparison =====")
    parallel_answers, parallel_time = await parallel_process(sub_questions)
    print(f"Parallel processing time: {parallel_time:.2f} seconds")
    sequential_answers, sequential_time = await sequential_process(sub_questions)
    print(f"Sequential processing time: {sequential_time:.2f} seconds")
    print(f"Parallel speedup: {sequential_time / parallel_time:.1f}x faster")

    # 4. Synthesize initial answer
    print("\n===== 4. Generating initial research brief =====")
    initial_draft = await synthesize_answers(question, sub_questions, parallel_answers)
    print("Initial draft generated.")

    # 5. Reflection optimization loop
    print("\n===== 5. Reflection Optimization =====")
    final_draft, history = await reflection_loop(question, initial_draft)

    # Output final result
    print("\n===== Final Research Brief =====")
    print(final_draft)

if __name__ == "__main__":
    asyncio.run(main())