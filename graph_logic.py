from collections import deque
import heapq

class KnowledgeBaseEngine:
    def __init__(self, forward_graph, backward_graph, skill_stats, skill_names):
        self.forward_graph = {float(k): [float(x) for x in v] for k, v in forward_graph.items()}
        self.backward_graph = {float(k): [float(x) for x in v] for k, v in backward_graph.items()}
        self.skill_stats = {float(k): v for k, v in skill_stats.items()}
        self.skill_names = {float(k): v for k, v in skill_names.items()}

    def find_missing_prerequisites(self, target_skill, mastery_map, threshold=0.65):
        target_skill = float(target_skill)
        missing = []
        visited = set()
        stack = [target_skill]
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            for prereq in self.backward_graph.get(curr, []):
                m = mastery_map.get(prereq, 0.45)
                if m < threshold:
                    missing.append({
                        "skill_id": prereq,
                        "skill_name": self.skill_names.get(prereq, f"Skill {int(prereq)}"),
                        "mastery": round(float(m), 3)
                    })
                stack.append(prereq)
        return missing

    def bfs_shortest_path(self, start_skill, goal_skill):
        s, g = float(start_skill), float(goal_skill)
        queue = deque([[s]])
        visited = {s}
        while queue:
            path = queue.popleft()
            curr = path[-1]
            if curr == g:
                return path
            for nxt in self.forward_graph.get(curr, []):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(path + [nxt])
        return [s, g] if s != g else [g]

    def astar_optimal_path(self, start_skill, goal_skill, mastery_map):
        s, g = float(start_skill), float(goal_skill)

        def step_cost(sk):
            diff = self.skill_stats.get(sk, {}).get("difficulty", 0.5)
            m = mastery_map.get(sk, 0.5)
            return 0.5 + diff + (1.0 - m)

        def heuristic(sk):
            return self.skill_stats.get(sk, {}).get("difficulty", 0.3)

        pq = [(heuristic(s), 0.0, [s])]
        best_g = {s: 0.0}
        while pq:
            f, cost, path = heapq.heappop(pq)
            curr = path[-1]
            if curr == g:
                return path, round(float(cost), 3)
            for nxt in self.forward_graph.get(curr, []):
                ng = cost + step_cost(nxt)
                if nxt not in best_g or ng < best_g[nxt]:
                    best_g[nxt] = ng
                    heapq.heappush(pq, (ng + heuristic(nxt), ng, path + [nxt]))
        fallback = [s, g] if s != g else [g]
        return fallback, round(float(sum(step_cost(x) for x in fallback)), 3)
