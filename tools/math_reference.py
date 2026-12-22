"""Record how math-verify, which TRL uses for accuracy_reward, grades answers. Results go to test/math_answer_test.rb.

Usage: python3 tools/math_reference.py test/fixtures/math_answers.json

Needs: pip install trl==1.20.0 math-verify==0.9.0
"""
import json
import logging
import sys

from trl.rewards import get_cosine_scaled_reward, reasoning_accuracy_reward
from trl.rewards.accuracy_rewards import _grade


def B(text):
    return r"\boxed{" + text + "}"


# (solution, answer)
PAIRS = [
# numbers
("42", B("42")), ("42", B("43")), ("42", "The answer is 42"), ("42", "The answer is $42$"), ("42", "42"), ("42", "I think $42$"),
("$42$", B("42.0")), ("1,234", B("1234")), ("1234", B("1,234")), ("-7", B("-7")), ("-7", B("7")), ("0.5", B(r"\frac{1}{2}")),
("0.5", B("1/2")), (r"\frac{1}{3}", B("0.333333")), (r"\frac{1}{3}", B("0.333")), (r"\frac{1}{3}", B(r"\frac{2}{6}")),
(r"$\frac{1}{3}$", B(r"\frac{1}{3}")), (r"$\frac{1}{3}$", B(r"\frac13")), (r"$\frac{1}{3}$", B(r"\dfrac{1}{3}")), ("1/3", B("1/3")),
("$2^{10}$", B("1024")), ("$10^{20}$", B("100000000000000000000")), ("$10^{20}$", B("100000000000000000001")), ("3.14159", B(r"\pi")),
("$007$", B("7")), (".5", B("0.5")), ("$1.5$", B(r"\frac{3}{2}")), (r"$1\frac{1}{2}$", B("1.5")), (r"$1\frac{1}{2}$", B(r"\frac{3}{2}")),
("$5!$", B("120")), ("$0$", B("0")), ("$0$", B("-0")), ("$1.23\\times 10^{3}$", B("1230")), ("$3\\cdot 4$", B("12")), ("$3*4$", B("12")),
("$6\\div 2$", B("3")), ("$-\\frac{1}{2}$", B(r"\frac{-1}{2}")), ("$-\\frac{1}{2}$", B("-0.5")), ("$2.50$", B("2.5")), ("$1{,}000$", B("1000")),
("100000000", B("10^8")), ("$1000000$", B(r"10^{6}")), ("$12$", B("12.0000001")), ("$12$", B("12.001")),
# percent, units, currency
("50%", B("50\\%")), ("50%", B("0.5")), ("50%", B("50")), ("$50\\%$", B(r"\frac{1}{2}")), ("$12.5\\%$", B("0.125")), ("$12.5\\%$", B("12.5")),
("$5$", B("5 \\text{ cm}")), ("$5$", B("5\\text{ cm}^2")), ("$5$", B("5 cm")), ("$20$", B("\\$20")), ("$20$", B("20 dollars")), ("$\\$20$", B("20")),
("$90^\\circ$", B("90")), ("$90$", B("90^\\circ")), ("$90^{\\circ}$", B("90 \\text{ degrees}")), ("$7$", B("7\\text{ apples}")), ("$5$", B(r"5\,\mathrm{m}")),
("$15$", B(r"15\text{ mph}")), ("$3$", B(r"3\text{ hours}")), ("$25$", B("25 percent")),
# roots, constants, functions
(r"$\sqrt{2}$", B(r"\sqrt{2}")), (r"$\sqrt{2}$", B(r"\sqrt2")), (r"$\sqrt{8}$", B(r"2\sqrt{2}")), (r"$\frac{\sqrt{2}}{2}$", B(r"\frac{1}{\sqrt{2}}")),
(r"$\sqrt{2}$", B("1.414214")), (r"$\sqrt{2}$", B("1.41")), (r"$\sqrt[3]{27}$", B("3")), (r"$\sqrt{16}$", B("4")), (r"$2\pi$", B(r"2\pi")),
(r"$2\pi$", B(r"\pi \cdot 2")), (r"$2\pi$", B("6.283185")), (r"$\pi$", B("3.14")), (r"$\frac{\pi}{4}$", B(r"\frac{1}{4}\pi")), (r"$e^2$", B("e^2")),
(r"$e^2$", B("7.389056")), (r"$\ln(2)$", B(r"\ln 2")), (r"$\log_{2}(8)$", B("3")), (r"$\log_2 8$", B("3")), (r"$\log_{10} 100$", B("2")),
(r"$\sin(\frac{\pi}{6})$", B(r"\frac{1}{2}")), (r"$\cos 0$", B("1")), (r"$\tan(\frac{\pi}{4})$", B("1")), (r"$|{-3}|$", B("3")), (r"$\left|-3\right|$", B("3")),
(r"$\lfloor 3.7 \rfloor$", B("3")), (r"$\lceil 3.2 \rceil$", B("4")), (r"$\binom{5}{2}$", B("10")), (r"$\ln 8$", B(r"3\ln 2")), (r"$3+2\sqrt{2}$", B(r"(1+\sqrt{2})^2")),
(r"$\sqrt{3}+\sqrt{2}$", B(r"\sqrt{2}+\sqrt{3}")), (r"$\sqrt{3}+\sqrt{2}$", B(r"\sqrt{5}")), (r"$2^{\frac{1}{2}}$", B(r"\sqrt{2}")), (r"$\arctan(1)$", B(r"\frac{\pi}{4}")),
# algebra
("$x+1$", B("1+x")), ("$x+1$", B("x+2")), ("$(x+1)^2$", B("x^2+2x+1")), ("$x^2-1$", B("(x-1)(x+1)")), ("$2x$", B("x \\cdot 2")), ("$2x$", B("2y")),
(r"$\frac{x^2-1}{x-1}$", B("x+1")), (r"$\frac{a}{b}$", B("a/b")), ("$3x^2$", B("3x^{2}")), ("$n(n+1)/2$", B(r"\frac{n(n+1)}{2}")), (r"$\sin^2 x+\cos^2 x$", B("1")),
("$ab$", B("ba")), ("$x$", B("x")), ("$x$", B("y")), ("$x_1$", B("x_1")), ("$x_1$", B("x_2")), (r"$2^{n+1}$", B(r"2\cdot 2^n")), (r"$\alpha+\beta$", B(r"\beta+\alpha")),
("$x^{-1}$", B(r"\frac{1}{x}")), ("$-(x-2)$", B("2-x")), ("$xy^2$", B("y^2x")), (r"$\sqrt{x^2}$", B("|x|")), (r"$\log(x^2)$", B(r"2\log(|x|)")), (r"$\frac{1}{2}x$", B(r"\frac{x}{2}")),
# equations, relations
("$x=5$", B("5")), ("$5$", B("x=5")), ("$x=5$", B("x=5")), ("$x=5$", B("y=5")), ("$x = 5$", B("5=x")), ("$y=2x+1$", B("y=1+2x")), ("$y=2x+1$", B("2x+1")), ("$2x+1$", B("y=2x+1")),
("$y=2x+1$", B("y-2x=1")), ("$y=2x+1$", B("2y=4x+2")), ("$x>5$", B("x>5")), ("$x>5$", B("5<x")), ("$x>5$", B("x<5")), ("$x>5$", B(r"x\geq 5")), (r"$x\le 5$", B(r"x\leq 5")),
("$x>5$", B(r"(5,\infty)")), (r"$x\ge 5$", B(r"[5,\infty)")), (r"$(5,\infty)$", B("x>5")), ("$1<x<3$", B("(1,3)")), ("$1<x<3$", B("1<x<3")), (r"$1\le x\le 3$", B("[1,3]")), ("$1<x<3$", B("3>x>1")),
("$2+3=5$", B("5")), ("$5$", B("2+3=5")), ("$x=2+3=5$", B("5")), ("$2x>10$", B("x>5")), ("$f(x)=x^2$", B("x^2")), ("$f(x)=x^2$", B("f(x)=x^2")), (r"$x\ne 3$", B(r"x\neq 3")), (r"$x \approx 3.14$", B("3.14")),
("$a=1,b=2$", B("1,2")), ("$a=1,b=2$", B("a=1,b=2")), ("$a=1,b=2$", B("b=2,a=1")), ("$x=1$ or $x=2$", B("1,2")),
# sets, tuples, intervals
("$1,2,3$", B("3,2,1")), ("$1,2,3$", B("1,2,3")), (r"$\{1,2,3\}$", B(r"\{3,1,2\}")), (r"$\{1,2\}$", B("1,2")), (r"$\{1,2\}$", B(r"\{1,2,3\}")), ("$(1,2)$", B("(1,2)")), ("$(1,2)$", B("(2,1)")),
("$(1,2)$", B("1,2")), ("$(2,1)$", B("1,2")), ("$1,2$", B("(1,2)")), ("$[1,2]$", B("[1,2]")), ("$[1,2]$", B("(1,2)")), ("$[1,2]$", B("1,2")), ("$[1,2)$", B("[1,2)")), ("$(1,2,3)$", B("(1,2,3)")), ("$(1,2,3)$", B("(3,2,1)")), ("$[1,2,3]$", B("[1,2,3]")),
(r"$(-\infty,3)$", B(r"(-\infty,3)")), (r"$(-\infty,1)\cup(2,\infty)$", B(r"(2,\infty)\cup(-\infty,1)")), (r"$(-\infty,1)\cup(2,\infty)$", B(r"(-\infty,1)\cup(3,\infty)")), (r"$\emptyset$", B(r"\emptyset")), (r"$\emptyset$", B(r"\{\}")),
(r"$\{\frac{1}{2},\frac{1}{3}\}$", B(r"\frac{1}{3},\frac{1}{2}")), (r"$\pm 2$", B("2,-2")), (r"$\pm 2$", B(r"\pm 2")), (r"$1\pm\sqrt{2}$", B(r"1+\sqrt{2},1-\sqrt{2}")), (r"$\left(\frac{1}{2},3\right)$", B("(0.5,3)")), (r"$(x,y)=(1,2)$", B("(1,2)")), (r"$x\in(1,2)$", B("(1,2)")), (r"$x\in[1,2]$", B("[1,2]")),
(r"$\mathbb{R}$", B(r"\mathbb{R}")), (r"$(-\infty,\infty)$", B(r"\mathbb{R}")), (r"$\{0\}\cup[1,2]$", B(r"[1,2]\cup\{0\}")), ("$1$ and $2$", B("1,2")), ("$1$ and $2$", B("1") + " and " + B("2")), ("$(3,\\frac{\\pi}{2})$", B(r"\left( 3, \frac{\pi}{2} \right)")),
# matrices, text, complex
(r"$\begin{pmatrix}1&2\\3&4\end{pmatrix}$", B(r"\begin{pmatrix}1&2\\3&4\end{pmatrix}")), (r"$\begin{pmatrix}1&2\\3&4\end{pmatrix}$", B(r"\begin{bmatrix}1&2\\3&4\end{bmatrix}")), (r"$\begin{pmatrix}1&2\\3&4\end{pmatrix}$", B(r"\begin{pmatrix}1&2\\4&3\end{pmatrix}")),
(r"$\begin{pmatrix}1\\2\end{pmatrix}$", B(r"\begin{pmatrix}1\\ 2\end{pmatrix}")), (r"$\begin{pmatrix}\frac12\\2\end{pmatrix}$", B(r"\begin{pmatrix}0.5\\ 2\end{pmatrix}")), ("$2+3i$", B("3i+2")), ("$2+3i$", B("2-3i")), ("$i^2$", B("-1")), (r"$(1+i)^2$", B("2i")), (r"$e^{i\pi}$", B("-1")),
(r"$\text{Yes}$", B(r"\text{Yes}")), (r"$\text{Yes}$", B(r"\text{No}")), (r"$\text{(A)}$", B("A")), ("$A$", B("A")), ("$A$", B(r"\text{A}")), ("$A$", B("B")), ("Paris", B("Paris")), ("no number here", B("5")), ("", B("5")),
# extraction
("42", "so \\boxed{41} but no: \\boxed{42}"), ("42", "\\boxed{42} and then a long discussion of the other possible approaches gives \\boxed{41}"), ("42", "The final answer is $42$. I hope it is correct."), ("42", "Final answer is $42$"),
("42", "Answer: $42$"), ("42", "answer: 42"), ("42", "$$42$$"), ("42", r"The answer is \(42\)"), ("42", r"The answer is \[42\]"), ("42", r"\fbox{42}"), ("42", "nothing"), ("42", ""), ("42", r"\boxed{42"), ("42", r"$\boxed{42}$"), ("42", r"\boxed{x = 42}"), ("42", r"\[ \boxed{42} \]"),
("The answer is $\\frac{1}{2}$.", B("0.5")), ("The answer is 12", B("12")), ("First 3, then 12", B("12")), ("First 3, then 12", B("3")), ("$3$ then $12$", B("12")), ("Answer: 15 because 3*5=15", B("15")), ("2+2", B("4")), ("(1+2)*3", B("9")), ("2^3", B("8")), ("$100", B("100")), ("-1/2", B("-0.5")), ("3 + 4 = 7", B("7")), ("x=3", B("3")), ("5%", B("5")), ("1 000 000", B("1000000")), ("3,5", B("3.5")),
("#### 72", B("72")), (B("72"), B("72")), (B(r"\frac{3}{4}"), B("0.75")), ("12 apples", B("12")), ("They sold 48/2 = <<48/2=24>>24 clips.\n#### 24", B("24")), (r"\sqrt{2}", B(r"\sqrt{2}")), (r"x^2", B("x^2")),
(r"$\int_0^1 x dx$", B(r"\frac{1}{2}")), (r"$\sum_{k=1}^{3} k$", B("6")), (r"$\frac{d}{dx}x^2$", B("2x")), (r"$\lim_{x\to 0} \frac{\sin x}{x}$", B("1")), (r"$2^{1000}$", B(r"2^{1000}")),
]

# Every expression of a group is graded as an answer to every other one.
GROUPS = [
 ["17","-17","17.0","0.17","17\\%","1.7\\times10^1","\\frac{34}{2}","\\frac{17}{100}","\\frac{17}{1}","x=17","17\\text{ km}","17 \\text{ and } 3","\\{17\\}","(17)","17!","\\sqrt{289}","289^{1/2}","\\lvert -17\\rvert","16+1","20-3","51/3","\\frac{51}{3}","17,000","17000","3,17","17^\\circ","17:1","17x","-(-17)","\\text{17}"],
 ["\\frac{x}{x+1}","1-\\frac{1}{x+1}","\\frac{1}{1+1/x}","x/(x+1)","x(x+1)^{-1}","\\frac{2x}{2x+2}","\\frac{x+1}{x}","y=\\frac{x}{x+1}","f(x)=\\frac{x}{x+1}","1-(x+1)^{-1}","\\frac{x^2}{x^2+x}","\\frac{x}{1+x}+0"],
 ["(2,3)","[2,3]","(2,3]","2<x<3","2\\leq x\\leq 3","x\\in(2,3)","x\\in[2,3]","\\{2,3\\}","2,3","3,2","(3,2)","x=2,x=3","x=2\\text{ or }x=3","2\\text{ and }3","\\left(2,3\\right)","x>2","(2,\\infty)","x\\ge2","2<x\\le3","(2.0,3.0)","(2,3)\\cup(3,4)","(\\frac{4}{2},3)","\\begin{pmatrix}2\\\\3\\end{pmatrix}","\\begin{pmatrix}2&3\\end{pmatrix}","[2,3)","x<3","3>x","x=(2,3)","(x,y)=(2,3)","2.5\\pm0.5"],
 ["\\frac{1+\\sqrt5}{2}","\\frac{1+\\sqrt{5}}{2}","\\frac{\\sqrt{5}+1}{2}","1.618034","\\frac{1}{2}+\\frac{\\sqrt{5}}{2}","\\frac{2}{\\sqrt{5}-1}","\\frac{1\\pm\\sqrt{5}}{2}","\\frac{1+\\sqrt{5}}{2},\\frac{1-\\sqrt{5}}{2}","0.5(1+\\sqrt{5})","2\\cos(\\pi/5)","2\\cos\\frac{\\pi}{5}","1.618","\\sqrt{\\frac{3+\\sqrt{5}}{2}}","x=\\frac{1+\\sqrt{5}}{2}","\\frac{1-\\sqrt{5}}{2}"],
 ["a^2+2ab+b^2","(a+b)^2","(b+a)(a+b)","a^2+b^2","a(a+2b)+b^2","(a+b)^{2}","A^2+2AB+B^2","c^2","z=(a+b)^2","2ab+a^2+b^2","(a-b)^2+4ab","\\frac{(a+b)^3}{a+b}"],
 ["x+y=1","y=1-x","1=x+y","2x+2y=2","x+y-1=0","x-y=1","y=-x+1","x+y=2","1-x","x+y\\le1","x+y\\leq 1","1\\ge x+y","y\\le 1-x","-x-y=-1"],
 ["2^{-3}","\\frac18","\\frac{1}{8}","0.125","12.5\\%","1/8","(\\frac{1}{2})^3","\\left(\\frac{1}{2}\\right)^{3}","e^{-3\\ln 2}","e^{-3\\ln(2)}","8^{-1}","\\frac{\\frac{1}{4}}{2}","\\log_{256}2","\\log_{256}(2)","\\frac{1}{2^3}","2^{3}"],
 ["\\text{Tuesday}","Tuesday","tuesday","\\text{tuesday}","\\textbf{Tuesday}","\\mathrm{Tuesday}","\\text{Monday}","\\text{(C)}","C","c","\\textbf{(C)}","\\text{C}","(C)","D","\\text{odd}","\\text{ODD}","\\text{east}"],
 ["\\emptyset","\\{\\}","\\{0\\}","0","(-\\infty,0)\\cup(0,\\infty)","x\\neq0","\\mathbb{R}","(-\\infty,\\infty)","(-\\infty,0]\\cup[0,\\infty)","\\mathbb{R}\\setminus\\{0\\}","x\\ne 0","[0,0]","\\infty","-\\infty","x<0","(-\\infty,0)","x\\le0"],
 ["\\pi r^2","r^2\\pi","\\pi \\cdot r^2","2\\pi r","\\pi r^{2}","A=\\pi r^2","\\frac{\\pi d^2}{4}","3.14r^2","\\pi R^2","\\pi(r)^2","r\\pi r"],
 ["\\sin 2x","2\\sin x\\cos x","\\sin(2x)","2\\sin(x)\\cos(x)","\\frac{2\\tan x}{1+\\tan^2 x}","1-(\\sin x-\\cos x)^2","\\cos 2x","\\sin{2x}","\\frac{2}{\\tan x+\\cot x}"],
 ["\\begin{pmatrix}1&0\\\\0&1\\end{pmatrix}","\\begin{bmatrix}1&0\\\\0&1\\end{bmatrix}","\\begin{pmatrix}1&0\\\\0&\\frac{2}{2}\\end{pmatrix}","\\begin{pmatrix}1&0\\\\0&-1\\end{pmatrix}","I","\\begin{pmatrix}1\\\\0\\end{pmatrix}","(1,0)","\\begin{pmatrix}x\\\\y\\end{pmatrix}","\\begin{pmatrix}\\sqrt{4}/2&0\\\\0&1\\end{pmatrix}","\\left[\\begin{matrix}1&0\\\\0&1\\end{matrix}\\right]"],
]


def main():
    logging.disable(logging.CRITICAL)
    message = [[{"content": B("4") + text}] for text in ("", "</think>" + B("5"), "</think>" + B("4"))]
    solution = ["4", "4", "4"]
    cosine = get_cosine_scaled_reward(max_len=10)
    result = {
        "pairs": [[solution, answer, _grade(solution, answer)[0]] for solution, answer in PAIRS],
        "groups": [{"expressions": group, "equal": ["".join(str(int(_grade(f"${gold}$", B(answer))[0])) for answer in group)
                                                    for gold in group]} for group in GROUPS],
        "reasoning": reasoning_accuracy_reward(message, solution),
        "cosine": [cosine([[{"content": B(answer)}]], ["4"], [[1] * length])[0] for answer in "45" for length in (1, 5, 10, 30)],
    }
    with open(sys.argv[1], "w") as output:
        json.dump(result, output, separators=(",", ":"))


if __name__ == "__main__":
    main()
