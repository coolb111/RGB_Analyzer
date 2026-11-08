// Run with: node tests/test_correlations.cjs
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const assert = require('node:assert/strict');

const source = fs.readFileSync(path.join(__dirname, '..', 'frontend', 'statistics.js'), 'utf8');
const context = {};
vm.createContext(context);
vm.runInContext(source + ';this.pearsonTest=pearson;this.spearmanTest=spearman;this.tableTest=correlationTable;', context);
const near = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);
near(context.pearsonTest([1, 2, 3, 4], [3, 5, 7, 9]), 1);
near(context.pearsonTest([1, 2, 3, 4], [9, 7, 5, 3]), -1);
near(context.spearmanTest([1, 2, 3, 4], [9, 7, 5, 3]), -1);
near(context.spearmanTest([1, 2, 2, 3], [3, 2, 2, 1]), -1);
assert.ok(Number.isNaN(context.pearsonTest([1, 1, 1], [1, 2, 3])));
const table = context.tableTest([{x: 1, y: 4}, {x: 2, y: 3}, {x: 3, y: 2}, {x: 4, y: 1}], ['x'], ['y'], 'spearman');
near(table[0].values[0], -1);
console.log('PASS: Pearson, Spearman, tied ranks, constant values and cross-table');
