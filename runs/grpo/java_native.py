"""Execute Java 21 fixtures through a typed adapter generated from the contract."""

import base64
import json
import re

METHOD = re.compile(r"\bpublic\s+static\s+([\w\[\]]+)\s+solve\s*\(([^)]*)\)")
CLASS = re.compile(r"\bpublic\s+(?:final\s+)?class\s+(\w+)")
DRIVER = r'''
import java.io.*;
import java.lang.reflect.Array;
import java.nio.charset.StandardCharsets;
import java.util.*;

class HaloDriver {
    static String text(String encoded) {
        return new String(Base64.getDecoder().decode(encoded), StandardCharsets.UTF_8);
    }

    static Map<String, Object> map(Object... pairs) {
        Map<String, Object> result = new LinkedHashMap<>();
        for (int i = 0; i < pairs.length; i += 2) result.put((String) pairs[i], pairs[i + 1]);
        return result;
    }

    static String json(Object value) throws Exception {
        if (value == null || value instanceof Boolean || value instanceof Number) return String.valueOf(value);
        if (value instanceof String s) {
            StringBuilder result = new StringBuilder("\"");
            for (int i = 0; i < s.length(); i++) {
                char c = s.charAt(i);
                if (c == '"' || c == '\\') result.append('\\').append(c);
                else if (c < 32) result.append(String.format("\\u%04x", (int) c));
                else result.append(c);
            }
            return result.append('"').toString();
        }
        List<String> parts = new ArrayList<>();
        if (value instanceof Map<?,?> m) {
            for (var e : m.entrySet()) parts.add(json(e.getKey()) + ":" + json(e.getValue()));
            return "{" + String.join(",", parts) + "}";
        }
        if (value instanceof Iterable<?> items) {
            for (Object item : items) parts.add(json(item));
        } else if (value.getClass().isArray()) {
            for (int i = 0; i < Array.getLength(value); i++) parts.add(json(Array.get(value, i)));
        } else if (value.getClass().isRecord()) {
            for (var field : value.getClass().getRecordComponents()) {
                parts.add(json(field.getName()) + ":" + json(field.getAccessor().invoke(value)));
            }
            return "{" + String.join(",", parts) + "}";
        } else throw new IllegalArgumentException("Unsupported output type");
        return "[" + String.join(",", parts) + "]";
    }
'''


def java_contract(reference):
    match = CLASS.search(reference)
    if match is None:
        raise ValueError("Missing public Java fixture class")
    contract = {"class_name": match[1]}
    entry = METHOD.search(reference)
    if entry is None:
        if not re.search(r"\bstatic\s+void\s+main\s*\(", reference):
            raise ValueError("Missing Java solve or main entry point")
        return {**contract, "main": True}
    parameters = [part.strip().split() for part in entry[2].split(",") if part.strip()]
    if any(len(part) != 2 for part in parameters):
        raise ValueError("Unsupported Java parameter declaration")
    return {**contract, "main": False, "result": entry[1], "parameters": parameters,
            "adapt": bool(re.search(r"\bstatic\s+\w+\s+adaptFixture\s*\(", reference))}


def literal(value, kind="Object"):
    if value is None:
        return "null"
    if kind.endswith("[]"):
        children = ", ".join(literal(item, kind[:-2]) for item in value)
        return f"new {kind}{{{children}}}"
    if isinstance(value, str):
        encoded = base64.b64encode(value.encode()).decode()
        decoded = f'text("{encoded}")'
        return f"{decoded}.charAt(0)" if kind == "char" else decoded
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return json.dumps(value, allow_nan=False) + ("L" if kind == "long" else "")
    if isinstance(value, list):
        return f"Arrays.asList(new Object[]{{{', '.join(literal(item) for item in value)}}})"
    if isinstance(value, dict):
        children = ", ".join(f"{literal(key)}, {literal(item)}" for key, item in value.items())
        return f"map({children})"
    raise ValueError("Unsupported Java fixture input")


def call_for(contract, value):
    cls, parameters = contract["class_name"], contract["parameters"]
    if contract["adapt"]:
        return f"{cls}.solve({cls}.adaptFixture({literal(value)}))"
    if isinstance(value, dict) and all(name in value for _, name in parameters):
        args = [literal(value[name], kind) for kind, name in parameters]
    elif len(parameters) == 1:
        kind = parameters[0][0]
        arg = json.dumps(value, ensure_ascii=False) if kind == "String" and not isinstance(value, str) else value
        args = [literal(arg, kind)]
    else:
        raise ValueError("Java fixture lacks a named argument")
    return f"{cls}.solve({', '.join(args)})"


def stage_java(payload, cwd, env, build):
    contract = payload["contract"]
    name = contract["class_name"]
    file = cwd / f"{name}.java"
    file.write_text(payload["source"])
    files = [str(file)]
    inputs = payload["inputs"]
    if not contract["main"]:
        arms = "\n".join(f"case {i} -> {call_for(contract, value)};" for i, value in enumerate(inputs))
        render = "result" if contract["result"] == "String" else "json(result)"
        driver = cwd / "HaloDriver.java"
        driver.write_text(DRIVER + f"""
    public static void main(String[] args) throws Exception {{
        int index = Integer.parseInt(new BufferedReader(new InputStreamReader(System.in)).readLine());
        Object result = switch (index) {{
            {arms}
            default -> throw new IllegalArgumentException("Invalid case index");
        }};
        System.out.println({render});
    }}
}}
""")
        files.append(str(driver))
        name = "HaloDriver"
        inputs = list(range(len(inputs)))
    build(["javac", "-J-Xmx384m", "--release", "21", "-proc:none", *files], cwd, env, build=True)
    return ["java", "-Xmx256m", "-cp", str(cwd), name], inputs
