T = readtable(xlsxFile, ...
        "Sheet", sheetName, ...
        "VariableNamingRule", "preserve");

    varNames = string(T.Properties.VariableNames);

    cclCol = find(strcmpi(strtrim(varNames), "CCLnr"), 1);
    motherCol = find(strcmpi(strtrim(varNames), "MotherCCLnr"), 1);

    if isempty(cclCol)
        error("CCLnr column not found in sheet %s", sheetName);
    end

    if isempty(motherCol)
        error("MotherCCLnr column not found in sheet %s", sheetName);
    end

    CCLnr = toNumeric(T{:, cclCol});
    MotherCCLnr = toNumeric(T{:, motherCol});
    BirthSize = toNumeric(T{:, birthSizeCol});
    DivTime = toNumeric(T{:, divTimeCol}) ./ 60;

    valid = ~isnan(CCLnr);

    CCLnr = CCLnr(valid);
    MotherCCLnr = MotherCCLnr(valid);
    BirthSize = BirthSize(valid);
    DivTime = DivTime(valid);

    % Map CCLnr to table row
    idToRow = containers.Map("KeyType", "char", "ValueType", "double");

    for r = 1:numel(CCLnr)
        k = idKey(CCLnr(r));
        if ~isKey(idToRow, k)
            idToRow(k) = r;
        end
    end

    % Build mother -> children map
    childrenMap = containers.Map("KeyType", "char", "ValueType", "any");

    hasMother = ~isnan(MotherCCLnr) & MotherCCLnr >= 0;

    for r = find(hasMother)'

        motherID = MotherCCLnr(r);
        childID = CCLnr(r);

        mk = idKey(motherID);

        if isKey(childrenMap, mk)
            childrenMap(mk) = unique([childrenMap(mk), childID], "stable");
        else
            childrenMap(mk) = childID;
        end
    end

    % IMPORTANT CORRECTION:
    % Use only original root mothers.
    % These are cells whose MotherCCLnr is -1 or NaN.
    % Do NOT use all keys of childrenMap, because that includes
    % intermediate mother cells and creates too many lineages.

    mothers = CCLnr(MotherCCLnr < 0 | isnan(MotherCCLnr));
    mothers = unique(mothers, "stable");

    % Ignore root mothers with no children
    keepRoot = false(size(mothers));

    for m = 1:numel(mothers)
        keepRoot(m) = isKey(childrenMap, idKey(mothers(m)));
    end

    mothers = mothers(keepRoot);

    nMothers = numel(mothers);

    longestLineages = cell(nMothers, 1);
    lineageLengths = zeros(nMothers, 1);

    for m = 1:nMothers
        longestLineages{m} = longestPathFromNode(mothers(m), childrenMap, {});
        lineageLengths(m) = numel(longestLineages{m});
    end

    % Make 2D matrices
    % rows = independent root lineages
    % columns = generations along longest lineage
    % 0 = no cell

    if nMothers == 0

        BirthSizeMatrix = [];
        DivisionTimeMatrix = [];
        LineageCCLnrMatrix = [];

    else

        maxLen = max(lineageLengths);

        BirthSizeMatrix = zeros(nMothers, maxLen);
        DivisionTimeMatrix = zeros(nMothers, maxLen);
        LineageCCLnrMatrix = zeros(nMothers, maxLen);

        for m = 1:nMothers

            lineage = longestLineages{m};

            for g = 1:numel(lineage)

                cellID = lineage(g);
                LineageCCLnrMatrix(m, g) = cellID;

                k = idKey(cellID);

                if isKey(idToRow, k)

                    rowIdx = idToRow(k);

                    BirthSizeMatrix(m, g) = BirthSize(rowIdx);
                    DivisionTimeMatrix(m, g) = DivTime(rowIdx);

                end
            end
        end
    end

    % Store result
    mediaResults(s).Media = string(sheetName);
    mediaResults(s).MotherCCLnr = mothers(:);
    mediaResults(s).LineageCCLnrMatrix = LineageCCLnrMatrix;
    mediaResults(s).BirthSizeMatrix = BirthSizeMatrix;
    mediaResults(s).DivisionTimeMatrix = DivisionTimeMatrix;

    xb_M = mediaResults(s).BirthSizeMatrix;

%--------------------------------------------------
% Helper functions

function x = toNumeric(v)

    if isnumeric(v)
        x = double(v);
    elseif iscell(v)
        x = str2double(string(v));
    elseif isstring(v) || ischar(v) || iscategorical(v)
        x = str2double(string(v));
    else
        x = str2double(string(v));
    end

end

function k = idKey(x)

    k = sprintf("%.15g", double(x));

end

function path = longestPathFromNode(node, childrenMap, visited)

    nodeKey = idKey(node);

    % Prevent infinite loop if accidental cycle exists
    if any(strcmp(visited, nodeKey))
        path = node;
        return;
    end

    visited{end+1} = nodeKey;

    % No child means end of this lineage
    if ~isKey(childrenMap, nodeKey)
        path = node;
        return;
    end

    children = childrenMap(nodeKey);

    bestChildPath = [];

    for c = 1:numel(children)

        childPath = longestPathFromNode(children(c), childrenMap, visited);

        if isempty(bestChildPath)
            bestChildPath = childPath;

        elseif numel(childPath) > numel(bestChildPath)
            bestChildPath = childPath;

        elseif numel(childPath) == numel(bestChildPath)

            % Tie breaker: choose smaller first child CCLnr
            if childPath(1) < bestChildPath(1)
                bestChildPath = childPath;
            end

        end
    end

    path = [node, bestChildPath];

end