import { fmt, localDerivative, type StepResult, type Value } from './logic';

/** Display number: the usual short form with a real minus sign. */
export const num = (x: number): string => fmt(x).replace('-', '−');

/** A second operand in parentheses when it is negative, so "a × (−3)" reads clearly. */
const operand = (x: number): string => (x < 0 ? `(${num(x)})` : num(x));

const SYMBOL: Record<string, string> = { '+': '+', '-': '−', '*': '×', '/': '÷' };

/** Short label for the operation of a node, shown in its box. */
export function opLabel(n: Value): string {
  switch (n.op) {
    case 'leaf':
    case 'const':
      return '';
    case 'pow':
      return `^${num(n.exponent)}`;
    case 'neg':
      return '−x';
    case '+':
    case '-':
    case '*':
    case '/':
      return SYMBOL[n.op];
    default:
      return n.op;
  }
}

/** One line for a forward step: the node, its formula with names, then with numbers. */
export function forwardText(n: Value): string {
  const [a, b] = n.children;
  const r = num(n.data);
  switch (n.op) {
    case '+':
    case '-':
    case '*':
    case '/': {
      const s = SYMBOL[n.op];
      return `${n.name} = ${a.name} ${s} ${b.name} = ${num(a.data)} ${s} ${operand(b.data)} = ${r}`;
    }
    case 'pow':
      return `${n.name} = ${a.name}^${num(n.exponent)} = ${operand(a.data)}^${num(n.exponent)} = ${r}`;
    case 'neg':
      return `${n.name} = −${a.name} = −${operand(a.data)} = ${r}`;
    case 'leaf':
    case 'const':
      return `${n.name} = ${r}`;
    default:
      return `${n.name} = ${n.op}(${a.name}) = ${n.op}(${num(a.data)}) = ${r}`;
  }
}

/** Why the local derivative d(parent)/d(child i) has the value it has. */
export function ruleText(parent: Value, i: number): string {
  const [a, b] = parent.children;
  const P = parent.name;
  const local = num(localDerivative(parent, i));
  switch (parent.op) {
    case '+':
      return `${P} = ${a.name} + ${b.name}, so a change in either input passes straight through: the local derivative is 1.`;
    case '-':
      return `${P} = ${a.name} − ${b.name}, so the local derivative is ${i === 0 ? '1' : '−1'}.`;
    case '*': {
      const other = i === 0 ? b : a;
      return `${P} = ${a.name} × ${b.name}, so the local derivative with respect to ${parent.children[i].name} is the other input, ${other.name} = ${num(other.data)}.`;
    }
    case '/':
      return i === 0
        ? `${P} = ${a.name} ÷ ${b.name}, so the local derivative with respect to ${a.name} is 1 ÷ ${b.name} = ${local}.`
        : `${P} = ${a.name} ÷ ${b.name}, so the local derivative with respect to ${b.name} is −${a.name} ÷ ${b.name}² = ${local}.`;
    case 'pow':
      return `${P} = ${a.name}^${num(parent.exponent)}, so the local derivative is ${num(parent.exponent)} × ${a.name}^${num(parent.exponent - 1)} = ${local}.`;
    case 'neg':
      return `${P} = −${a.name}, so the local derivative is −1.`;
    case 'tanh':
      return `${P} = tanh(${a.name}), so the local derivative is 1 − ${P}² = ${local}.`;
    case 'relu':
      return `${P} = relu(${a.name}), so the local derivative is 1 when ${a.name} is above 0 and 0 otherwise. Here ${a.name} = ${num(a.data)}.`;
    case 'sigmoid':
      return `${P} = sigmoid(${a.name}), so the local derivative is ${P} × (1 − ${P}) = ${local}.`;
    case 'exp':
      return `${P} = exp(${a.name}), so the local derivative is ${P} itself, ${local}.`;
    case 'log':
      return `${P} = log(${a.name}), so the local derivative is 1 ÷ ${a.name} = ${local}.`;
    default:
      return '';
  }
}

/** One line for a backward step: grad(child) += local x grad(parent), with the numbers. */
export function backwardText(r: StepResult): string {
  const c = r.child.name;
  return `grad(${c}) += local × grad(${r.parent.name}) = ${operand(r.local)} × ${operand(r.parentGrad)} = ${num(r.delta)}, so grad(${c}) = ${num(r.childGradAfter)}`;
}
