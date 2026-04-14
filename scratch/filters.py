class SignalFilter:
    def __init__(self, tap: list):
        self.tap = tap

    def convolve(self, ipsequence: list):
        opsequence = []

        n = len(ipsequence)
        m = len(self.tap)

        for i in range(n):
            term = 0

            for j in range(m):
                if (i-j) >= 0:
                    term += ipsequence[i-j] * self.tap[j]

            opsequence.append(term)

        return opsequence
