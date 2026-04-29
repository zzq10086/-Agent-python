#!/usr/bin/env python3
"""
自动化单元测试生成 Agent
这是一个完整的AI驱动的自动化单元测试生成工具，支持多种编程语言
和LLM模型集成。
"""

import os
import json
import re
import subprocess
import sys
import argparse
from typing import List, Dict, Any, Optional, Tuple
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("test_agent.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("UnitTestAgent")


class ProgrammingLanguage(Enum):
    """支持的编程语言"""
    PYTHON = "python"
    JAVA = "java"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    GO = "go"
    CSHARP = "csharp"
    RUBY = "ruby"
    PHP = "php"

    @classmethod
    def from_file_extension(cls, extension: str) -> 'ProgrammingLanguage':
        """根据文件扩展名确定编程语言"""
        extension = extension.lower().strip('.')
        mapping = {
            'py': cls.PYTHON,
            'java': cls.JAVA,
            'js': cls.JAVASCRIPT,
            'ts': cls.TYPESCRIPT,
            'go': cls.GO,
            'cs': cls.CSHARP,
            'rb': cls.RUBY,
            'php': cls.PHP
        }
        return mapping.get(extension, cls.PYTHON)  # 默认Python


@dataclass
class CodeAnalysisResult:
    """代码分析结果"""
    functions: List[Dict[str, Any]]
    classes: List[Dict[str, Any]]
    imports: List[str]
    complexity_score: float
    coverage_before: float = 0.0


@dataclass
class GeneratedTest:
    """生成的测试用例"""
    function_name: str
    test_code: str
    description: str
    expected_coverage_increase: float
    test_type: str  # unit, integration, edge_case


class LLMInterface(ABC):
    """LLM接口抽象类"""

    @abstractmethod
    def generate_test_code(self, source_code: str, function_info: Dict[str, Any],
                           language: ProgrammingLanguage, existing_tests: str = "") -> str:
        """生成测试代码"""
        pass

    @abstractmethod
    def analyze_code_coverage(self, source_code: str, test_results: str) -> Dict[str, Any]:
        """分析代码覆盖率"""
        pass


class OpenAILLM(LLMInterface):
    """OpenAI LLM实现"""

    def __init__(self, api_key: str, model: str = "gpt-4"):
        self.api_key = api_key
        self.model = model
        try:
            import openai
            self.client = openai.OpenAI(api_key=api_key)
        except ImportError:
            logger.error("OpenAI库未安装，请安装：pip install openai")
            sys.exit(1)

    def generate_test_code(self, source_code: str, function_info: Dict[str, Any],
                           language: ProgrammingLanguage, existing_tests: str = "") -> str:
        """使用OpenAI生成测试代码"""
        function_name = function_info['name']
        function_signature = function_info.get('signature', '')
        function_docstring = function_info.get('docstring', '')

        prompt = f"""
        你是一个专业的软件测试工程师。请为以下{language.value}函数生成单元测试代码。

        函数信息：
        函数名：{function_name}
        签名：{function_signature}
        文档：{function_docstring}

        源代码：
        ```{language.value}
        {source_code}
        ```

        现有测试代码：
        ```{language.value}
        {existing_tests}
        ```

        要求：
        1. 生成完整的、可运行的测试代码
        2. 包含边界条件测试、正常情况测试和异常情况测试
        3. 使用适当的测试框架（Python用pytest，JavaScript用Jest等）
        4. 为每个测试用例添加清晰的注释说明
        5. 确保测试覆盖率高
        6. 代码要符合{language.value}的最佳实践

        只返回测试代码，不要包含其他解释或说明。
        """

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个专业的软件测试工程师，专注于生成高质量的单元测试代码。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,
                max_tokens=1500
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"OpenAI API调用失败: {e}")
            return ""

    def analyze_code_coverage(self, source_code: str, test_results: str) -> Dict[str, Any]:
        """分析代码覆盖率"""
        prompt = f"""
        分析以下代码的测试覆盖率情况：

        源代码：
        ```
        {source_code}
        ```

        测试结果：
        ```
        {test_results}
        ```

        请分析：
        1. 哪些代码行没有被测试覆盖
        2. 哪些边界条件没有被测试
        3. 哪些异常情况没有被处理
        4. 建议需要补充的测试用例

        以JSON格式返回结果，包含以下字段：
        - uncovered_lines: 未覆盖的行号列表
        - missing_edge_cases: 缺失的边界条件
        - missing_exceptions: 缺失的异常处理
        - suggested_tests: 建议补充的测试用例描述
        """

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个代码质量分析专家。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=1000
            )
            response_text = response.choices[0].message.content.strip()
            # 提取JSON内容
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return {}
        except Exception as e:
            logger.error(f"覆盖率分析失败: {e}")
            return {}


class CodeAnalyzer:
    """代码分析器"""

    def __init__(self, language: ProgrammingLanguage):
        self.language = language

    def analyze(self, source_code: str) -> CodeAnalysisResult:
        """分析源代码"""
        if self.language == ProgrammingLanguage.PYTHON:
            return self._analyze_python(source_code)
        elif self.language == ProgrammingLanguage.JAVASCRIPT:
            return self._analyze_javascript(source_code)
        else:
            return self._analyze_generic(source_code)

    def _analyze_python(self, source_code: str) -> CodeAnalysisResult:
        """分析Python代码"""
        import ast

        try:
            tree = ast.parse(source_code)
            functions = []
            classes = []
            imports = []

            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    func_info = {
                        'name': node.name,
                        'args': [arg.arg for arg in node.args.args],
                        'returns': ast.unparse(node.returns) if node.returns else None,
                        'docstring': ast.get_docstring(node) or "",
                        'line_number': node.lineno,
                        'signature': f"def {node.name}({', '.join([arg.arg for arg in node.args.args])})"
                    }
                    functions.append(func_info)
                elif isinstance(node, ast.ClassDef):
                    class_info = {
                        'name': node.name,
                        'methods': [n.name for n in node.body if isinstance(n, ast.FunctionDef)],
                        'docstring': ast.get_docstring(node) or "",
                        'line_number': node.lineno
                    }
                    classes.append(class_info)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    if isinstance(node, ast.Import):
                        imports.extend([alias.name for alias in node.names])
                    else:
                        imports.append(node.module)

            # 简单的复杂度评分（基于函数数量和参数数量）
            complexity_score = len(functions) * 2 + sum(len(f['args']) for f in functions)

            return CodeAnalysisResult(
                functions=functions,
                classes=classes,
                imports=imports,
                complexity_score=complexity_score
            )

        except Exception as e:
            logger.error(f"Python代码分析失败: {e}")
            return CodeAnalysisResult(
                functions=[],
                classes=[],
                imports=[],
                complexity_score=0
            )

    def _analyze_javascript(self, source_code: str) -> CodeAnalysisResult:
        """分析JavaScript代码（简化版）"""
        functions = []
        classes = []
        imports = []

        # 使用正则表达式提取函数信息（简化版）
        function_pattern = r'function\s+(\w+)\s*\(([^)]*)\)\s*{([^}]*)}'
        class_pattern = r'class\s+(\w+)\s*{([^}]*)}'
        import_pattern = r'(?:import\s+.*?from\s+[\'"]([^\'"]+)[\'"]|require\s*\([\'"]([^\'"]+)[\'"]\))'

        # 提取函数
        for match in re.finditer(function_pattern, source_code):
            func_name = match.group(1)
            params = [p.strip() for p in match.group(2).split(',') if p.strip()]
            func_body = match.group(3)
            functions.append({
                'name': func_name,
                'args': params,
                'docstring': "",
                'line_number': source_code[:match.start()].count('\n') + 1,
                'signature': f"function {func_name}({', '.join(params)})"
            })

        # 提取类
        for match in re.finditer(class_pattern, source_code):
            class_name = match.group(1)
            class_body = match.group(2)
            methods = re.findall(r'(\w+)\s*\([^)]*\)\s*{', class_body)
            classes.append({
                'name': class_name,
                'methods': methods,
                'docstring': "",
                'line_number': source_code[:match.start()].count('\n') + 1
            })

        # 提取导入
        for match in re.finditer(import_pattern, source_code):
            if match.group(1):
                imports.append(match.group(1))
            if match.group(2):
                imports.append(match.group(2))

        complexity_score = len(functions) * 2 + len(classes) * 3

        return CodeAnalysisResult(
            functions=functions,
            classes=classes,
            imports=imports,
            complexity_score=complexity_score
        )

    def _analyze_generic(self, source_code: str) -> CodeAnalysisResult:
        """通用代码分析（简化版）"""
        # 简单的启发式分析
        line_count = len(source_code.split('\n'))
        function_count = len(re.findall(r'(?:function|def|void|public|private|protected).*?\(', source_code))
        class_count = len(re.findall(r'(?:class|interface|struct)\s+\w+', source_code))

        return CodeAnalysisResult(
            functions=[],
            classes=[],
            imports=[],
            complexity_score=function_count * 2 + class_count * 3 + line_count / 10
        )


class TestExecutor:
    """测试执行器"""

    def __init__(self, language: ProgrammingLanguage):
        self.language = language

    def run_tests(self, source_file: str, test_file: str) -> Dict[str, Any]:
        """运行测试并获取结果"""
        if self.language == ProgrammingLanguage.PYTHON:
            return self._run_python_tests(source_file, test_file)
        elif self.language == ProgrammingLanguage.JAVASCRIPT:
            return self._run_javascript_tests(source_file, test_file)
        else:
            return {"success": False, "error": "Unsupported language"}

    def _run_python_tests(self, source_file: str, test_file: str) -> Dict[str, Any]:
        """运行Python测试"""
        try:
            # 确保测试文件存在
            if not os.path.exists(test_file):
                return {"success": False, "error": "Test file not found"}

            # 运行pytest
            result = subprocess.run(
                ['pytest', '-v', '--cov', os.path.dirname(source_file), test_file],
                capture_output=True,
                text=True,
                timeout=60
            )

            coverage_match = re.search(r'(\d+)%', result.stdout)
            coverage = int(coverage_match.group(1)) if coverage_match else 0

            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "coverage": coverage,
                "test_count": len(re.findall(r'PASSED', result.stdout)),
                "failed_count": len(re.findall(r'FAILED', result.stdout))
            }
        except Exception as e:
            logger.error(f"Python测试执行失败: {e}")
            return {"success": False, "error": str(e)}

    def _run_javascript_tests(self, source_file: str, test_file: str) -> Dict[str, Any]:
        """运行JavaScript测试"""
        try:
            # 确保测试文件存在
            if not os.path.exists(test_file):
                return {"success": False, "error": "Test file not found"}

            # 运行Jest
            result = subprocess.run(
                ['jest', test_file, '--coverage'],
                capture_output=True,
                text=True,
                timeout=60
            )

            coverage_match = re.search(r'Statement Coverage\s+:\s+(\d+)%', result.stdout)
            coverage = int(coverage_match.group(1)) if coverage_match else 0

            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "coverage": coverage,
                "test_count": len(re.findall(r'PASS', result.stdout)),
                "failed_count": len(re.findall(r'FAIL', result.stdout))
            }
        except Exception as e:
            logger.error(f"JavaScript测试执行失败: {e}")
            return {"success": False, "error": str(e)}


class UnitTestAgent:
    """主Agent类"""

    def __init__(self, llm: LLMInterface, language: ProgrammingLanguage):
        self.llm = llm
        self.language = language
        self.code_analyzer = CodeAnalyzer(language)
        self.test_executor = TestExecutor(language)
        self.max_iterations = 5
        self.target_coverage = 90.0

    def generate_tests(self, source_file: str, test_file: str) -> bool:
        """生成并优化测试"""
        try:
            # 读取源代码
            with open(source_file, 'r', encoding='utf-8') as f:
                source_code = f.read()

            # 读取现有测试（如果存在）
            existing_tests = ""
            if os.path.exists(test_file):
                with open(test_file, 'r', encoding='utf-8') as f:
                    existing_tests = f.read()

            # 分析代码
            logger.info(f"正在分析代码: {source_file}")
            analysis_result = self.code_analyzer.analyze(source_code)
            logger.info(f"找到 {len(analysis_result.functions)} 个函数和 {len(analysis_result.classes)} 个类")

            # 初始测试执行（如果有现有测试）
            current_coverage = 0.0
            if existing_tests:
                logger.info("运行现有测试...")
                test_result = self.test_executor.run_tests(source_file, test_file)
                current_coverage = test_result.get('coverage', 0)
                logger.info(f"当前覆盖率: {current_coverage}%")

            iteration = 0
            while current_coverage < self.target_coverage and iteration < self.max_iterations:
                iteration += 1
                logger.info(f"迭代 {iteration}/{self.max_iterations} - 目标覆盖率: {self.target_coverage}%")

                # 为每个未充分测试的函数生成测试
                generated_tests = []
                for function_info in analysis_result.functions:
                    func_name = function_info['name']
                    logger.info(f"为函数生成测试: {func_name}")

                    # 生成测试代码
                    test_code = self.llm.generate_test_code(
                        source_code=source_code,
                        function_info=function_info,
                        language=self.language,
                        existing_tests=existing_tests
                    )

                    if test_code:
                        generated_tests.append(GeneratedTest(
                            function_name=func_name,
                            test_code=test_code,
                            description=f"测试 {func_name} 函数",
                            expected_coverage_increase=10.0,  # 估计值
                            test_type="unit"
                        ))

                # 合并测试代码
                new_test_content = self._merge_test_code(existing_tests, generated_tests)

                # 保存测试文件
                with open(test_file, 'w', encoding='utf-8') as f:
                    f.write(new_test_content)

                # 运行测试
                logger.info("运行新生成的测试...")
                test_result = self.test_executor.run_tests(source_file, test_file)

                if not test_result.get('success', False):
                    logger.warning("测试执行失败，尝试修复...")
                    # 可以添加测试修复逻辑
                    continue

                new_coverage = test_result.get('coverage', 0)
                logger.info(f"新覆盖率: {new_coverage}% (之前: {current_coverage}%)")

                # 检查覆盖率是否提升
                if new_coverage <= current_coverage:
                    logger.warning("覆盖率没有提升，尝试生成更多边界条件测试")
                    # 生成额外的边界条件测试
                    self._generate_edge_case_tests(source_code, existing_tests, test_file)
                    test_result = self.test_executor.run_tests(source_file, test_file)
                    new_coverage = test_result.get('coverage', 0)

                current_coverage = new_coverage
                existing_tests = new_test_content

                # 检查是否达到目标
                if current_coverage >= self.target_coverage:
                    logger.info(f"达到目标覆盖率: {current_coverage}%")
                    break

            logger.info(f"最终覆盖率: {current_coverage}%")
            return current_coverage >= self.target_coverage

        except Exception as e:
            logger.error(f"测试生成失败: {e}")
            return False

    def _merge_test_code(self, existing_tests: str, new_tests: List[GeneratedTest]) -> str:
        """合并现有测试和新生成的测试"""
        if not existing_tests.strip():
            # 如果没有现有测试，创建新的测试文件
            if self.language == ProgrammingLanguage.PYTHON:
                return self._create_python_test_header() + "\n\n" + "\n\n".join([t.test_code for t in new_tests])
            elif self.language == ProgrammingLanguage.JAVASCRIPT:
                return self._create_javascript_test_header() + "\n\n" + "\n\n".join([t.test_code for t in new_tests])

        # 简单合并策略：将新测试添加到现有测试末尾
        return existing_tests + "\n\n" + "\n\n".join([t.test_code for t in new_tests])

    def _create_python_test_header(self) -> str:
        """创建Python测试文件头"""
        return """import pytest
import unittest
from unittest.mock import patch, MagicMock

# 这里导入要测试的模块
# from your_module import YourClass, your_function
"""

    def _create_javascript_test_header(self) -> str:
        """创建JavaScript测试文件头"""
        return """const { describe, it, expect } = require('@jest/globals');
// 这里导入要测试的模块
// const { YourClass, yourFunction } = require('./your-module');
"""

    def _generate_edge_case_tests(self, source_code: str, existing_tests: str, test_file: str):
        """生成边界条件测试"""
        logger.info("生成边界条件测试...")
        # 这里可以添加专门的边界条件测试生成逻辑
        # 为了简化，我们只是添加一些通用的边界测试模板
        edge_case_template = """
# 边界条件测试
def test_edge_cases():
    # 测试空输入
    # assert your_function(None) == expected_result

    # 测试极大值
    # assert your_function(very_large_value) == expected_result

    # 测试极小值
    # assert your_function(very_small_value) == expected_result

    # 测试异常输入
    # with pytest.raises(ValueError):
    #     your_function(invalid_input)
"""
        with open(test_file, 'a', encoding='utf-8') as f:
            f.write("\n\n" + edge_case_template)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='自动化单元测试生成Agent')
    parser.add_argument('--source-file', required=True, help='源代码文件路径')
    parser.add_argument('--test-file', required=True, help='测试文件路径')
    parser.add_argument('--api-key', required=True, help='OpenAI API密钥')
    parser.add_argument('--model', default='gpt-4', help='LLM模型名称')
    parser.add_argument('--language', default='python', choices=[lang.value for lang in ProgrammingLanguage],
                        help='编程语言')
    parser.add_argument('--target-coverage', type=float, default=90.0, help='目标覆盖率百分比')
    parser.add_argument('--max-iterations', type=int, default=5, help='最大迭代次数')

    args = parser.parse_args()

    # 确定编程语言
    language = ProgrammingLanguage(args.language)
    if language == ProgrammingLanguage.PYTHON and not args.source_file.endswith('.py'):
        # 尝试从文件扩展名推断
        extension = os.path.splitext(args.source_file)[1][1:]
        try:
            language = ProgrammingLanguage.from_file_extension(extension)
        except ValueError:
            pass

    logger.info(f"使用编程语言: {language.value}")

    # 初始化LLM
    llm = OpenAILLM(api_key=args.api_key, model=args.model)

    # 初始化Agent
    agent = UnitTestAgent(llm=llm, language=language)
    agent.target_coverage = args.target_coverage
    agent.max_iterations = args.max_iterations

    # 生成测试
    logger.info("开始生成单元测试...")
    success = agent.generate_tests(args.source_file, args.test_file)

    if success:
        logger.info("✅ 测试生成成功！")
        return 0
    else:
        logger.error("❌ 测试生成失败")
        return 1


if __name__ == "__main__":
    sys.exit(main())